DEVICE = 0

from training_common import run_fold


if __name__ == "__main__":
    run_fold(2, device=DEVICE)
