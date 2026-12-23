"""Общий запуск обучения и тестирования для пяти фолдов."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "training_prepared"
RUNS_DIR = ROOT / "data" / "training_runs"
SEED = 47
VARIANTS = ("base", "manual", "synthetic", "combined", "control", "manual_control")
CONDITIONS = ("clean", "noise_10", "noise_20")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_manual_control(folder):
    import yaml

    def paths(name):
        return set((folder / f"train_{name}.txt").read_text(encoding="utf-8").splitlines())

    base, manual, control = paths("base"), paths("manual"), paths("control")
    if len(base) != 2160 or manual & control != base or len(manual) != 2310 or len(control) != 2310:
        raise ValueError(f"Проверьте состав train для {folder}")
    target = folder / "train_manual_control.txt"
    target.write_text("\n".join(sorted(manual | control)) + "\n", encoding="utf-8")
    config = yaml.safe_load((folder / "control.yaml").read_text(encoding="utf-8"))
    config["train"] = f"{folder.name}/{target.name}"
    (folder / "manual_control.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def run_fold(fold, device=0):
    parser = argparse.ArgumentParser(description=f"Обучение YOLO26n, фолд {fold}")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--runs", type=Path, default=RUNS_DIR)
    parser.add_argument("--device", type=int, default=device)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--control", action="store_true", help="Добавить вариант база + 150 синтетических")
    selection.add_argument("--variant", choices=VARIANTS, help="Запустить только указанный вариант")
    selection.add_argument("--extra-150", action="store_true", help="Только два варианта со 150 синтетическими сценами")
    args = parser.parse_args()
    if args.batch < 1 or args.epochs < 1 or min(args.device, args.workers) < 0:
        parser.error("Нужны положительные batch/epochs и неотрицательные device/workers")
    data = args.data.resolve()
    manifest = read_json(data / "manifest.json")
    fold_data = data / f"fold_{fold:02}"

    import torch
    import yaml
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import load_checkpoint

    version = importlib.metadata.version("ultralytics")
    if version != "8.4.47":
        raise RuntimeError(f"Ожидалась Ultralytics 8.4.47, установлена {version}")
    if not torch.cuda.is_available() or args.device >= torch.cuda.device_count():
        raise RuntimeError("Устройство CUDA недоступно. Проверьте драйвер, сборку PyTorch и номер GPU.")
    # Первый экземпляр также скачивает исходный файл весов, если его ещё нет.
    initial = YOLO("yolo26n.pt")
    weights = Path(initial.ckpt_path).resolve()
    del initial
    torch.cuda.set_device(args.device)
    settings = {
        "epochs": args.epochs, "batch": args.batch, "imgsz": 640, "seed": SEED,
        "optimizer": "AdamW", "lr0": 0.001, "amp": True, "deterministic": True,
        "workers": args.workers, "cache": False, "patience": 0,
    }
    series = args.runs.resolve()
    series.mkdir(parents=True, exist_ok=True)
    configuration = {**settings, "dataset_sha256": manifest["dataset_sha256"],
                     "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                     "ultralytics": version, "torch": torch.__version__}
    config_path = series / "series.json"
    if config_path.is_file() and read_json(config_path) != configuration:
        raise ValueError(f"Настройки серии отличаются: {config_path}. Укажите другую папку --runs.")
    write_json(config_path, configuration)

    variants = [args.variant] if args.variant else VARIANTS[:5 if args.control else 4]
    if args.extra_150:
        variants = ("control", "manual_control")
    if "manual_control" in variants:
        prepare_manual_control(fold_data)
    for variant in variants:
        run = series / fold_data.name / variant
        run.mkdir(parents=True, exist_ok=True)
        finished = run / "metrics.json"
        best, last = (run / "training" / "weights" / name for name in ("best.pt", "last.pt"))
        if finished.is_file():
            if not best.is_file() or not last.is_file():
                raise FileNotFoundError(f"Результаты есть, но отсутствуют веса в {best.parent}")
            print(f"{fold_data.name}/{variant}: уже готов")
            continue
        dataset_yaml = fold_data / f"{variant}.yaml"
        split_config = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
        for split in ("train", "val", "test"):
            source = data / split_config[split]
            (run / f"{split}.txt").write_bytes(source.read_bytes())
        write_json(run / "settings.json", {**configuration, "fold": fold, "variant": variant,
                                           "gpu": torch.cuda.get_device_name(args.device),
                                           "device": args.device, "data": str(dataset_yaml)})
        epoch_log = run / "epochs.json"
        history = read_json(epoch_log) if epoch_log.is_file() else {}
        training_stats = run / "training_stats.json"

        class MeasuredTrainer(DetectionTrainer):
            step_calls = 0

            def optimizer_step(self):
                super().optimizer_step()
                self.step_calls += 1

        def record_epoch(trainer):
            if trainer.batch_size != args.batch:
                raise RuntimeError("Ultralytics изменил batch из-за нехватки памяти. "
                                   "Выберите меньший одинаковый --batch и новую папку --runs.")
            epoch = str(trainer.epoch + 1)
            if epoch in history:
                return  # финальная валидация вызывает тот же callback повторно
            history[epoch] = {
                "seconds": float(trainer.epoch_time),
                "optimizer_steps": trainer.step_calls,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(args.device) / 1024**3,
                "peak_reserved_gib": torch.cuda.max_memory_reserved(args.device) / 1024**3,
            }
            write_json(epoch_log, history)
            trainer.step_calls = 0

        if not training_stats.is_file():
            resume = False
            if last.is_file():
                checkpoint = load_checkpoint(str(last))[1]
                completed_epochs = int(checkpoint.get("epoch", -1)) + 1
                resume = checkpoint.get("optimizer") is not None and 0 < completed_epochs < args.epochs
                del checkpoint
                if resume:
                    history = {epoch: row for epoch, row in history.items() if int(epoch) <= completed_epochs}
                elif not (best.is_file() and len(history) == args.epochs):
                    raise RuntimeError(f"Чекпойнт нельзя продолжить: {last}. Используйте новую папку --runs.")
            if resume or not last.is_file() or not best.is_file():
                torch.cuda.reset_peak_memory_stats(args.device)
                model = YOLO(str(last if resume else weights))
                model.add_callback("on_fit_epoch_end", record_epoch)
                start = time.perf_counter()
                model.train(trainer=MeasuredTrainer, resume=resume, data=str(dataset_yaml),
                            device=args.device, project=str(run), name="training",
                            exist_ok=True, plots=True, **settings)
                wall_time = time.perf_counter() - start
                del model
                gc.collect()
                torch.cuda.empty_cache()
            else:
                wall_time = None
            if not best.is_file() or not last.is_file() or len(history) != args.epochs:
                raise RuntimeError(f"Обучение не завершилось штатно: {run}")
            write_json(training_stats, {
                "epochs": len(history), "training_seconds": sum(row["seconds"] for row in history.values()),
                "last_invocation_wall_seconds": wall_time,
                "optimizer_steps": sum(row["optimizer_steps"] for row in history.values()),
                "peak_allocated_gib": max(row["peak_allocated_gib"] for row in history.values()),
                "peak_reserved_gib": max(row["peak_reserved_gib"] for row in history.values()),
            })

        scores = {}
        detector = YOLO(str(best))
        for condition in CONDITIONS:
            eval_yaml = dataset_yaml if condition == "clean" else fold_data / f"{condition}.yaml"
            score = detector.val(data=str(eval_yaml), split="test", device=args.device,
                                 imgsz=settings["imgsz"], batch=args.batch, workers=args.workers,
                                 project=str(run / "evaluation"), name=condition, exist_ok=True, plots=True)
            box = score.box
            scores[condition] = {"map50_95": float(box.map), "map50": float(box.map50),
                                 "precision": float(box.mp), "recall": float(box.mr),
                                 "classes": {str(cls): dict(zip(("precision", "recall", "ap50", "ap50_95"),
                                                                map(float, box.class_result(i))))
                                             for i, cls in enumerate(box.ap_class_index)}}
        write_json(finished, {"fold": fold, "variant": variant, "scores": scores,
                              "resources": read_json(training_stats)})
        del detector
        gc.collect()
        torch.cuda.empty_cache()
