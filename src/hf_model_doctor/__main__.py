"""Allow running via `python -m hf_model_doctor`."""

import sys
from hf_model_doctor.cli import main

if __name__ == "__main__":
    sys.exit(main())
