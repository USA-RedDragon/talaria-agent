"""Pet lifecycle with real profile storage and an offline bucket."""

import json
import shutil
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

import blob_storage
from agent.pet import store
from tests.test_blob_storage_s3 import Bucket


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / 'profile'
    root.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(root))
    return root


@pytest.fixture
def remote(home, monkeypatch):
    bucket = Bucket()
    monkeypatch.setattr(blob_storage, '_new_s3_client', lambda config: bucket)
    (home / 'config.yaml').write_text('blob_storage:\n  driver: s3\n  s3:\n    bucket: test-bucket\n')
    return blob_storage.storage_for_home(home)


def test_generated_pet_survives_cold_cache(home, remote):
    pet = store.register_local_pet(b'first', slug='My Pet', display_name='Hatchling')
    assert remote.exists('pets/my-pet/spritesheet.webp')
    with remote.get('pets/my-pet/pet.json') as manifest:
        assert json.load(manifest)['createdBy'] == 'generator'
    assert pet.spritesheet.read_bytes() == b'first'
    assert pet.directory == home / 'cache/pet-assets/my-pet'
    shutil.rmtree(pet.directory)
    assert store.unique_slug('My Pet') == 'my-pet-2'
    assert store.installed_pets() == [pet]
    assert pet.spritesheet.read_bytes() == b'first'
    stamp = pet.spritesheet.stat().st_mtime_ns
    assert store.resolve_active_pet('my-pet') == pet
    assert pet.spritesheet.stat().st_mtime_ns == stamp
    remote.put('pets/my-pet/spritesheet.webp', b'replacement')
    assert store.load_pet('my-pet').spritesheet.read_bytes() == b'replacement'
    remote.delete('pets/my-pet/spritesheet.webp')
    assert store.resolve_active_pet('my-pet') is None


def test_petdex_install_and_export_without_local_files(home, remote, monkeypatch):
    from agent.pet import manifest

    entry = SimpleNamespace(spritesheet_url='https://petdex.dev/sprite.png', pet_json_url='', display_name='Cat')
    monkeypatch.setattr(manifest, 'find_entry', lambda slug, timeout: entry)
    monkeypatch.setattr(store, '_download', lambda url, dest, timeout: dest.write_bytes(b'image'))
    pet = store.install_pet('cat')
    assert remote.exists('pets/cat/spritesheet.png')
    shutil.rmtree(pet.directory)
    monkeypatch.setattr(manifest, 'find_entry', lambda *a, **kw: pytest.fail('already installed'))
    assert store.install_pet('cat') == pet
    pet.spritesheet.write_bytes(b'stale cache')
    remote.put('pets/cat/.ignored.png', b'skip')
    remote.put('pets/cat/spritesheet.png.part', b'skip')
    filename, data = store.export_pet('cat')
    assert filename == 'cat.zip'
    with ZipFile(BytesIO(data)) as archive:
        assert archive.namelist() == ['cat/pet.json', 'cat/spritesheet.png']
        assert archive.read('cat/spritesheet.png') == b'image'
        assert json.loads(archive.read('cat/pet.json'))['spritesheetPath'] == 'spritesheet.png'
    assert not (home / 'pets/cat').exists()


@pytest.mark.parametrize('backend', ['filesystem', 'remote'])
def test_rename_collision_and_delete(home, request, backend):
    storage = request.getfixturevalue('remote') if backend == 'remote' else blob_storage.Filesystem(home)
    storage.put('pets/hatch/pet.json', b'{"spritesheetPath":"custom.PNG", "createdBy":"generator"}')
    storage.put('pets/hatch/custom.PNG', b'new')
    storage.put('pets/taken/sprite.png', b'old')
    assert store.rename_pet('hatch', 'Taken') == 'hatch'
    assert store.load_pet('hatch').display_name == 'Taken'
    assert store.rename_pet('hatch', 'TAKEN') == 'hatch'
    assert store.load_pet('hatch').display_name == 'TAKEN'
    assert store.load_pet('taken').spritesheet.read_bytes() == b'old'
    assert store.rename_pet('hatch', 'New Pet') == 'new-pet'
    assert not storage.list('pets/hatch/').items
    assert store.load_pet('hatch') is None
    pet = store.load_pet('new-pet')
    assert pet.generated and pet.spritesheet.read_bytes() == b'new'
    assert json.loads((pet.directory / 'pet.json').read_text())['id'] == 'new-pet'
    if backend == 'filesystem':
        assert pet.directory == home / 'pets/new-pet'
        assert not (home / 'pets/hatch').exists()
    else:
        shutil.rmtree(pet.directory)
    assert store.remove_pet('new-pet')
    assert not storage.list('pets/new-pet/').items
    assert not pet.directory.exists()
    assert not store.remove_pet('new-pet')
    assert [pet.slug for pet in store.installed_pets()] == ['taken']


def test_failed_rename_preserves_original(remote, monkeypatch):
    pet = store.register_local_pet(b'hatch', slug='egg')
    original = blob_storage.S3.put

    def fail(self, key, *args, **kwargs):
        if key == 'pets/hen/pet.json':
            raise blob_storage.BlobStorageError('unavailable')
        original(self, key, *args, **kwargs)

    monkeypatch.setattr(blob_storage.S3, 'put', fail)
    with pytest.raises(OSError):
        store.rename_pet('egg', 'Hen')
    assert store.installed_pets() == [pet]
    assert not remote.list('pets/hen/').items


def test_filesystem_preserves_sidecars_for_export_rename_and_remove(home):
    directory = store.register_local_pet(b'original', slug='egg').directory
    (directory / 'license.txt').write_bytes(b'copyright')
    (directory / '.hidden').write_bytes(b'hidden')
    (directory / 'nested').mkdir()
    (directory / 'nested/data').write_bytes(b'nested')
    (directory / 'link.txt').symlink_to(directory / 'license.txt')
    with ZipFile(BytesIO(store.export_pet('egg')[1])) as archive:
        assert archive.namelist() == ['egg/license.txt', 'egg/pet.json', 'egg/spritesheet.webp']
        assert archive.read('egg/license.txt') == b'copyright'
    assert store.rename_pet('egg', 'Bird') == 'bird'
    assert not directory.exists()
    moved = home / 'pets/bird'
    assert (moved / 'license.txt').read_bytes() == b'copyright'
    assert (moved / '.hidden').read_bytes() == b'hidden'
    assert (moved / 'nested/data').read_bytes() == b'nested'
    assert store.remove_pet('bird')
    assert not moved.exists()


@pytest.mark.parametrize('failed_file', ['pet.json', 'spritesheet.webp'])
def test_failed_publication_neither_installs_nor_overwrites_a_sheet(remote, monkeypatch, failed_file):
    pet = store.register_local_pet(b'first', slug='existing')
    original = blob_storage.S3.put

    def fail(self, key, *args, **kwargs):
        if key.endswith(f'/{failed_file}'):
            raise blob_storage.BlobStorageError('unavailable')
        original(self, key, *args, **kwargs)

    monkeypatch.setattr(blob_storage.S3, 'put', fail)
    for slug in ['existing', 'new']:
        with pytest.raises(store.PetStoreError):
            store.register_local_pet(b'replacement', slug=slug, display_name='Replacement')
    assert not remote.list('pets/new/').items
    assert store.installed_pets() == [pet]
    with remote.get('pets/existing/spritesheet.webp') as sheet:
        assert sheet.read() == b'first'


def test_export_rpc_uses_worker_and_remote_bytes(monkeypatch, remote):
    import base64
    import threading
    from queue import Queue

    from tui_gateway import server

    remote.put('pets/pup/sprite.png', b'original')
    threads = []
    real_get = blob_storage.S3.get

    def record(self, key):
        threads.append(threading.get_ident())
        return real_get(self, key)

    monkeypatch.setattr(blob_storage.S3, 'get', record)
    received = Queue()
    req = {'id': 'export', 'method': 'pet.export', 'params': {'slug': 'pup'}}
    assert server.dispatch(req, SimpleNamespace(write=received.put)) is None
    result = received.get(timeout=5)
    assert 'result' in result, result
    with ZipFile(BytesIO(base64.b64decode(result['result']['zipBase64']))) as archive:
        assert archive.read('pup/sprite.png') == b'original'
    assert threads and threading.get_ident() not in threads
    assert {'pet.info.meta', 'pet.remove', 'pet.rename', 'pet.export'} <= server._LONG_HANDLERS


def test_traversal_and_symlinks_never_resolve_or_export(home):
    root = store.pets_dir()
    outside = home / 'outside.png'
    outside.write_bytes(b'private')
    folder = root / 'cat'
    folder.mkdir()
    (folder / 'pet.json').write_text('{"spritesheetPath":"../../outside.png"}')
    (folder / 'sprite.webp').symlink_to(outside)
    assert store.load_pet('cat') is None
    with ZipFile(BytesIO(store.export_pet('cat')[1])) as archive:
        assert archive.namelist() == ['cat/pet.json']
    assert store.thumbnail_png('../../outside') is None
    assert store.load_pet('../cat') is None
    assert not store.remove_pet('../cat')
    assert not store.rename_pet('../cat', 'dog')
    with pytest.raises(store.PetStoreError):
        store.export_pet('../cat')
    (root / '.thumbs').mkdir(exist_ok=True)
    (root / '.thumbs/cat.png').symlink_to(outside)
    assert store.thumbnail_png('cat') is None
    assert outside.read_bytes() == b'private'


def test_cold_cache_rejects_link_and_ignores_stale_local_install(home, remote):
    remote.put('pets/mouse/sprite.png', b'original')
    legacy = home / 'pets/mouse'
    legacy.mkdir(parents=True)
    (legacy / 'sprite.png').write_bytes(b'pre-migration')
    cache = home / 'cache/pet-assets'
    cache.mkdir(parents=True)
    (cache / 'mouse').symlink_to(legacy, target_is_directory=True)
    with pytest.raises(OSError):
        store.load_pet('mouse')
    assert store.remove_pet('mouse')
    assert store.load_pet('mouse') is None
    assert (legacy / 'sprite.png').read_bytes() == b'pre-migration'


def test_cached_thumbnails_follow_installed_sheet(home, remote):
    from PIL import Image

    pet = store.register_local_pet(Image.new('RGBA', (16, 16), 'red'), slug='fox')
    thumb = home / 'pets/.thumbs/fox.png'
    first = store.thumbnail_png('fox')
    assert first and thumb.read_bytes() == first
    pet = store.register_local_pet(Image.new('RGBA', (16, 16), 'blue'), slug='fox')
    second = store.thumbnail_png('fox')
    assert second and first != second
    assert not remote.list('pets/.thumbs/').items
    assert store.remove_pet(pet.slug)
    assert not thumb.exists()
    assert not pet.spritesheet.exists()


def test_hatch_rpc_keeps_drafts_and_blobs_in_requested_profile(home, remote, monkeypatch):
    from PIL import Image
    from agent.pet import generate
    from agent.pet.generate.orchestrate import _run_parallel
    from hermes_constants import get_hermes_home
    from tui_gateway import server

    worker = home / 'profiles/worker'
    worker.mkdir(parents=True)
    (worker / 'config.yaml').write_bytes((home / 'config.yaml').read_bytes())
    monkeypatch.setattr(server, '_hermes_home', home)
    monkeypatch.setattr(server, '_profile_home', lambda name: worker if name == 'worker' else None)
    monkeypatch.setattr(server, '_pet_pick_provider', lambda *a, **kw: object())
    monkeypatch.setattr(server, '_pet_emit', lambda *a: None)
    workers = []

    def draft(prompt, **kwargs):
        workers.extend(_run_parallel(lambda _: get_hermes_home(), [1], cancelled=lambda: False, on_cancel_log=''))
        file = worker / 'generated.png'
        Image.new('RGBA', (8, 8), 'green').save(file)
        kwargs['on_draft'](0, file)

    def hatch(**kwargs):
        pet = store.register_local_pet(kwargs['base_image'], slug=kwargs['slug'], display_name=kwargs['display_name'])
        return SimpleNamespace(slug=pet.slug, display_name=pet.display_name, validation={})

    monkeypatch.setattr(generate, 'generate_base_drafts', draft)
    monkeypatch.setattr(generate, 'hatch_pet', hatch)
    response = server.handle_request({'id': 1, 'method': 'pet.generate', 'params': {'profile': 'worker', 'prompt': 'Fox'}})
    assert 'result' in response, response
    token = response['result']['token']
    assert (worker / 'cache/pet-gen' / token / 'draft-0.png').exists()
    params = {'profile': 'worker', 'token': token, 'name': 'Fox'}
    response = server.handle_request({'id': 2, 'method': 'pet.hatch', 'params': params})
    assert 'result' in response, response
    assert response['result']['pet']['spritesheetBase64']
    assert not remote.list('pets/').items
    scoped = blob_storage.storage_for_home(worker)
    assert scoped.exists('pets/fox/spritesheet.webp') and scoped.exists('pets/fox/pet.json')
    assert not scoped.list('cache/').items
    assert workers == [worker]
    from agent.pet.generate import imagegen

    monkeypatch.setattr(imagegen, 'resolve_provider', lambda **kw: workers.append(get_hermes_home()))
    monkeypatch.setattr(imagegen, 'list_sprite_providers', lambda: [])
    server.handle_request({'id': 3, 'method': 'pet.generate.status', 'params': {'profile': 'worker'}})
    assert workers == [worker, worker]
    assert 'pet.generate.status' in server._LONG_HANDLERS


def test_hatch_only_accepts_profile_draft_paths(home, monkeypatch):
    from tui_gateway import server

    stage = home / 'cache/pet-gen'
    stage.mkdir(parents=True)
    (home / 'draft-0.png').write_bytes(b'unrelated')
    (stage / '0123456789ab').symlink_to(home, target_is_directory=True)
    monkeypatch.setattr(server, '_pet_pick_provider', lambda *a, **kw: pytest.fail('bad draft reached provider'))
    for token in ('../..', '0123456789ab'):
        params = {'name': 'Test', 'token': token}
        response = server.handle_request({'id': 2, 'method': 'pet.hatch', 'params': params})
        assert response['error']['code'] == 4004
