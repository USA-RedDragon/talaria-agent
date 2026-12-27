import os
import traceback

import diagnostic
import walks


if __name__ == "__main__":
    try:
        walks.install(32)
        diagnostic.main()
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)
