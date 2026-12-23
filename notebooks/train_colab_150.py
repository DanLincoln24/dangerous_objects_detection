import argparse
import gc
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


DATA_ROOT = Path("/content/drive/MyDrive/KP_data")
RUNS_ROOT = DATA_ROOT / "training_runs_150"
SYNTHETIC_VARIANT = "base_synthetic_150"
COMBINED_VARIANT = "base_manual_150_synthetic_150"
TRAINING_SETTINGS = {
    "epochs": 15,
    "batch": 16,
    "imgsz": 640,
    "seed": 47,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "warmup_epochs": 3.0,
    "close_mosaic": 10,
    "nbs": 64,
    "amp": True,
    "deterministic": True,
    "workers": 2,
    "cache": False,
    "patience": 0,
    "val": True,
    "plots": True,
}

# Эти JPEG из исходного набора Ultralytics может исправлять на месте.
# Рабочие копии позволяют сохранить оригиналы на Drive.
LOCAL_JPEGS = {
    "ugr_pistol_00107.jpg",
    "ugr_pistol_00181.jpg",
    "ugr_pistol_00188.jpg",
    "ugr_pistol_00611.jpg",
    "ugr_pistol_00648.jpg",
    "ugr_pistol_00952.jpg",
}


def stage_images(source, destination, prefix, filenames, *, nested=False):
    images = source / "images"
    labels = source / "labels"
    staged_images = destination / "images"
    staged_labels = destination / "labels"
    staged_images.mkdir(parents=True, exist_ok=True)
    staged_labels.mkdir(parents=True, exist_ok=True)

    if nested:
        selected = set(filenames)
        paths = {path.name: path for path in images.rglob("*") if path.name in selected}
    else:
        paths = {name: images / name for name in filenames}

    staged = []
    for name in filenames:
        target = staged_images / f"{prefix}_{name}"
        label = f"{Path(name).stem}.txt"
        if prefix == "base" and name in LOCAL_JPEGS:
            shutil.copyfile(paths[name], target)
        else:
            target.symlink_to(paths[name])
        (staged_labels / f"{prefix}_{label}").symlink_to(labels / label)
        staged.append(target.as_posix())
    return staged


def write_list(path, images):
    path.write_text("\n".join(images) + "\n", encoding="utf-8")
    return path.name


def prepare_datasets(data_root, workspace, variants):
    import yaml

    base = data_root / "base_dataset_3000"
    train = workspace / "train"
    base_train = stage_images(base, train, "base", BASE_TRAIN)
    base_val = stage_images(base, workspace / "val", "base", BASE_VAL)
    synthetic = stage_images(
        data_root / "synthetic_3000", train, "synthetic", SYNTHETIC_150
    )
    manual = []
    if COMBINED_VARIANT in variants:
        manual = stage_images(
            data_root / "manual_150", train, "manual", MANUAL_150, nested=True
        )

    val_list = write_list(workspace / "val.txt", base_val)
    datasets = {}
    for variant in variants:
        extra = manual if variant == COMBINED_VARIANT else []
        train_images = base_train + extra + synthetic
        train_list = write_list(workspace / f"{variant}.txt", train_images)
        config = {
            "path": workspace.as_posix(),
            "train": train_list,
            "val": val_list,
            "names": {0: "firearm", 1: "cold_weapon"},
        }
        dataset = workspace / f"{variant}.yaml"
        dataset.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        datasets[variant] = dataset
        print(f"{variant}: train={len(train_images)}, val={len(base_val)}", flush=True)
    return datasets


def keep_requested_batch(trainer):
    if trainer.batch_size != TRAINING_SETTINGS["batch"]:
        raise RuntimeError("Ultralytics изменил батч. Для этого опыта нужен батч 16.")


def main():
    parser = argparse.ArgumentParser(
        description="Два дополнительных прогона YOLO26n на одном разбиении в Colab."
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--runs", type=Path, default=RUNS_ROOT)
    parser.add_argument(
        "--variant",
        choices=("all", SYNTHETIC_VARIANT, COMBINED_VARIANT),
        default="all",
    )
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        parser.exit(1, "В Colab выберите среду выполнения с GPU.\n")

    variants = (
        (SYNTHETIC_VARIANT, COMBINED_VARIANT) if args.variant == "all" else (args.variant,)
    )
    data_root = args.data_root.expanduser().resolve()
    runs = args.runs.expanduser().resolve()
    print("Подготовка ссылок на файлы Google Drive", flush=True)
    with TemporaryDirectory(prefix="yolo150-") as directory:
        datasets = prepare_datasets(data_root, Path(directory), variants)
        for variant, dataset in datasets.items():
            model = YOLO("yolo26n.pt")
            model.add_callback("on_fit_epoch_end", keep_requested_batch)
            model.train(
                data=str(dataset),
                device=0,
                project=str(runs / variant),
                name="training",
                exist_ok=False,
                **TRAINING_SETTINGS,
            )
            print(f"{variant}: результаты в {model.trainer.save_dir}", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()

BASE_TRAIN = """
oi_0027b445b545ae1c.jpg oi_0065a51ab60e59fe.jpg oi_0065a9f1ac8ca2b4.jpg oi_0068bcb4b206c6f9.jpg
oi_00d1e939c70f17f0.jpg oi_00e57fff9d65a8a2.jpg oi_00e71dd7bd07a35d.jpg oi_010dce7cb9251d5e.jpg
oi_010fc688dbee9670.jpg oi_013bc45321bef9c3.jpg oi_017c8de936318a81.jpg oi_019264cb06ab9c35.jpg
oi_01a6ef2ebff837d3.jpg oi_01cf8125a27d477b.jpg oi_01fdd21ac29706bc.jpg oi_020fe9bf9144e53b.jpg
oi_027c5d8272d87b32.jpg oi_028d68c9bfcbc360.jpg oi_029bb6e673425f20.jpg oi_02c3f9f98c94ee0f.jpg
oi_02d97c9c74818c14.jpg oi_02ea4f631efee116.jpg oi_0304ad7f7fe22b23.jpg oi_0315e60e498caa4c.jpg
oi_03a76011de8d470a.jpg oi_03d51a7823b79dfc.jpg oi_03e4bb9a4c3685b7.jpg oi_03f58d4588cfbc81.jpg
oi_04453c7b2a60dc3d.jpg oi_044b569c3ba18575.jpg oi_047130dfa480f390.jpg oi_04ee91bdfffc2c4a.jpg
oi_0515b85b5559f179.jpg oi_054867d71726756e.jpg oi_05582daf6814b091.jpg oi_0560936240ced314.jpg
oi_05dbbd4317ad1bf6.jpg oi_05ef9906a404669b.jpg oi_05f2055559f6633c.jpg oi_06131e8083876ec7.jpg
oi_065c7e3482399cfb.jpg oi_0678842cb5745a0b.jpg oi_06e79c13400643e2.jpg oi_06f860c6e7b5559f.jpg
oi_0714ba87e14391c7.jpg oi_078fb48c94eb245c.jpg oi_08d1868f368d2b55.jpg oi_08d7adec77778b7a.jpg
oi_08e1d5e8f4d2cb9e.jpg oi_08ec9988804c49bd.jpg oi_09061212bc38d3c7.jpg oi_090897e8ebc8adf5.jpg
oi_091e8de4e5942b8a.jpg oi_095097022580c38a.jpg oi_0977e7e687bafb92.jpg oi_09b4b3d0008c9191.jpg
oi_0a01bacf8d0664b9.jpg oi_0a39a931c495827d.jpg oi_0a46f9b3afe642f2.jpg oi_0a7dd973336999df.jpg
oi_0a81306a4f77c265.jpg oi_0a82da55ed950074.jpg oi_0b2c4310d5629e70.jpg oi_0c73b72d82c32b12.jpg
oi_0cc3124a3238341f.jpg oi_0cc98323ed2e4fc5.jpg oi_0d25f1cf15f5b3b4.jpg oi_0d3778d01cc38bb9.jpg
oi_0d3f3f4e0634026b.jpg oi_0d4986b545f98b96.jpg oi_0d98fcdd5e425cf9.jpg oi_0da8356816714813.jpg
oi_0dca85a81d729ddb.jpg oi_0e0334cfa09a4637.jpg oi_0e048a4f911279f4.jpg oi_0e42733e2e82b4a2.jpg
oi_0e8a5a9efc693cf5.jpg oi_0ea1255bbe3ddb30.jpg oi_0f22eaf0d420239f.jpg oi_0f50833cd8bcbee6.jpg
oi_0f9cde9b86c937f5.jpg oi_0fa00534f3913797.jpg oi_0faa94bec638caab.jpg oi_0fdfafc64070e1e7.jpg
oi_101caa9aa5457a4f.jpg oi_10413067e2b88fdf.jpg oi_106e029772d694a7.jpg oi_107b7526e51dfdbe.jpg
oi_10bcc2ecfd75244a.jpg oi_10c2fffe87561592.jpg oi_10fdc831420b8968.jpg oi_115399fbff2f8f4a.jpg
oi_11c25413a421009c.jpg oi_131a31401b071bda.jpg oi_138730f1ee2999fb.jpg oi_13fbb53617d018de.jpg
oi_14c8c84d0892ce6f.jpg oi_14ed72ff841b8402.jpg oi_15408390ae83e385.jpg oi_1562c292a7db4dd3.jpg
oi_15668e3075e27fb9.jpg oi_15ae6310fb427bba.jpg oi_15b039d70c1b315a.jpg oi_15dc624c3700d181.jpg
oi_15fbe378c2c421f4.jpg oi_1603a19a961725a1.jpg oi_162ed8cf6fa49de2.jpg oi_16b2ada0c198aee8.jpg
oi_1744c35ee1a96b60.jpg oi_17aae2f3b198f94c.jpg oi_17aec9329f538b94.jpg oi_17b410a70cff3291.jpg
oi_17d5bbb5ab62b479.jpg oi_185f36fb3f044a00.jpg oi_187f16fd56c13fbe.jpg oi_188d5f731db1ca6a.jpg
oi_18ecd241b66559dc.jpg oi_19495295c52c9a34.jpg oi_198bbd2796390596.jpg oi_198e7e92d504d88d.jpg
oi_1992a44f1ecbd74b.jpg oi_19afe37c931299da.jpg oi_1a7544cff439c995.jpg oi_1a771ed89dcc8d24.jpg
oi_1aa8044a5a9ebd79.jpg oi_1ab8e7de21729223.jpg oi_1bc58d11556cd6b4.jpg oi_1c599c9c4959e24b.jpg
oi_1c60c3a3bbddc658.jpg oi_1c7365887d7cbea7.jpg oi_1caa6d1b149263ea.jpg oi_1cbe73f1b39d14a8.jpg
oi_1d3e180659dbeaab.jpg oi_1d9d6fa0c2ac65fa.jpg oi_1db3abae5f8b29d7.jpg oi_1e2f056f84a39218.jpg
oi_1e32255b85e73687.jpg oi_1e325c47de2bbc31.jpg oi_1e35b9b3d040665a.jpg oi_1fd4aa24eae1fa53.jpg
oi_1ff3de2ac2590f7f.jpg oi_2090ed2cec0836b6.jpg oi_218dafb82779b0b4.jpg oi_21b1208bdfbbe594.jpg
oi_21f6fbe4a5cf1adc.jpg oi_22abe70144e4c86f.jpg oi_22c45935db1999b3.jpg oi_22eb59085128b90a.jpg
oi_23196738ebc046f3.jpg oi_236ae9eb063c209d.jpg oi_238dfc6965c98a79.jpg oi_23b57b3011e62954.jpg
oi_24238ce76f91c525.jpg oi_243949b9909ae9d9.jpg oi_2470d43321ae2e5d.jpg oi_252c97859df86a42.jpg
oi_25ad6cce9a706a5d.jpg oi_25d8f73f45e45c08.jpg oi_26281ba127e953b1.jpg oi_26456807f28f54db.jpg
oi_26655bce4d862c51.jpg oi_266a1ed2789eec8c.jpg oi_270fe3cf8a833f17.jpg oi_27208ca555cd0e19.jpg
oi_27bd3b0dbc8db152.jpg oi_27e513ef99325936.jpg oi_28247d5c8eac3688.jpg oi_28261a1e2606450d.jpg
oi_2888503469d8da09.jpg oi_28a0006dfc36df70.jpg oi_290edf989b093a69.jpg oi_297d3a3139bddcd6.jpg
oi_29802482fc0016c5.jpg oi_29c1d14a3247cdd7.jpg oi_29ff174232c8cd67.jpg oi_2a20064ed8d158af.jpg
oi_2ada1d573ecf3c85.jpg oi_2af4c82fdcb00157.jpg oi_2b93097116810426.jpg oi_2c5a20af91db266e.jpg
oi_2ccb46900f52ff58.jpg oi_2d4f358260ec7591.jpg oi_2d784da35913eceb.jpg oi_2e04af0134f9884d.jpg
oi_2e519b93d66374a4.jpg oi_2f50daa1bc6c5fbd.jpg oi_2f6225fe07abd355.jpg oi_2fd1392813ed43a9.jpg
oi_2fe503a4b44b18c2.jpg oi_3041eefbd104ff42.jpg oi_31bf860d486776c4.jpg oi_31d349060096551b.jpg
oi_31d90d7c50ac0ee3.jpg oi_3220f0fa4d7ec2e4.jpg oi_3226c3c4000d8e99.jpg oi_32273104bdd318a6.jpg
oi_3290a592c43416ed.jpg oi_32bd408d6b2fbd81.jpg oi_33047af96d05a37f.jpg oi_33d3294103709f61.jpg
oi_3456915a383c848c.jpg oi_355676fe0c2eda42.jpg oi_35773cb9330a3376.jpg oi_35f182d22be421bd.jpg
oi_36029c7ef9400237.jpg oi_3632ed446a133656.jpg oi_3725b748f0139e04.jpg oi_37d2923e1d9f5044.jpg
oi_38182275598f49b7.jpg oi_3820af22afaa632b.jpg oi_386f7887405c6796.jpg oi_38da33454b8a9c20.jpg
oi_38e1a9719f3f42c7.jpg oi_3958c3bd9e632077.jpg oi_396e9db834ebc06a.jpg oi_397f4a5089877d9f.jpg
oi_39b348ac5d1d99b8.jpg oi_39ca9b377b4d48ee.jpg oi_39ccffd04703cfcf.jpg oi_39ee5f7b412c4e0b.jpg
oi_3a0215e1a7798c7f.jpg oi_3b2ee35460ab0b4f.jpg oi_3b9cb8e5369e3d52.jpg oi_3bd65faf4be2675e.jpg
oi_3bff3d769a4799b0.jpg oi_3c4e8066dbe0dd34.jpg oi_3ccb9466d096b6b0.jpg oi_3d01415dc2912724.jpg
oi_3d62d16299028c97.jpg oi_3d6f95241e759de8.jpg oi_3dfdd9586b7fc05e.jpg oi_3e11244a67a684c6.jpg
oi_3e7a9329ba00857c.jpg oi_3ed73e841f8aa182.jpg oi_3f0b170dc0c7f807.jpg oi_3f9a39859c8be644.jpg
oi_3fd54e855924dca1.jpg oi_401da6cdaf41f93f.jpg oi_4089a15321ddc99f.jpg oi_40a333ec2ac8ac5a.jpg
oi_40a54c8641a34cbb.jpg oi_41a4ceb2721b302f.jpg oi_41cf6d3b7ac31d2c.jpg oi_41e6a07c59e6c884.jpg
oi_41f903a400efbd40.jpg oi_420371dbcfe3c5e2.jpg oi_4276d09fe05ba02c.jpg oi_42d9666ced76d61f.jpg
oi_43497d4fa4bc31b8.jpg oi_4485d4f8f43bd046.jpg oi_45c2169b2fa939bd.jpg oi_462b9a5bc48da32e.jpg
oi_469d7de51ae887f1.jpg oi_46a24f830d69d8ca.jpg oi_4711147942ad71fb.jpg oi_4723e2f16f2c4d24.jpg
oi_4743412c50a6c407.jpg oi_47db2dd6cca8211d.jpg oi_47f05c205381415e.jpg oi_48cebc6ee03cb471.jpg
oi_48f2b380da1b4327.jpg oi_4a580434f0a7f1f4.jpg oi_4ac26e20bdbcf262.jpg oi_4afb7f9893ea6a11.jpg
oi_4afc380e9a907351.jpg oi_4c12936d37f9a2e8.jpg oi_4c51a3a15ebf1b30.jpg oi_4d0ee6635e290993.jpg
oi_4d8aaa5bae81e482.jpg oi_4d965e6fb5cd5c5d.jpg oi_4dd26746d0761b54.jpg oi_4dea139b941b5405.jpg
oi_4e2cfce41d5834d2.jpg oi_4ee8f992f381263c.jpg oi_4efbc057c4d0857e.jpg oi_4f20fbef4ba835c8.jpg
oi_4f30dc4b8e2a583d.jpg oi_4ff2b306db9846ba.jpg oi_5006f6ce40142eea.jpg oi_50df4f4bf7d955af.jpg
oi_5113bec2aa5c2d5e.jpg oi_521fd1deca0d722b.jpg oi_530a1b8559339136.jpg oi_532e3395d3ea0e20.jpg
oi_5367a0e0fa21750e.jpg oi_53712b781c43c82f.jpg oi_53e6c78a96117ed3.jpg oi_54687f638bd8bae1.jpg
oi_54f7e19aad75a24a.jpg oi_552a5bf12ceb4609.jpg oi_558c89e602f59d58.jpg oi_56776de02ec8f8cd.jpg
oi_5677c48ca6fdaa4f.jpg oi_56a8a328cdccfa32.jpg oi_5706dd0df45b8450.jpg oi_57889567831b68c0.jpg
oi_57a9c9cf38969ec9.jpg oi_57f95c97ca51ed17.jpg oi_588aff70ac2fe2c5.jpg oi_588dd9de5dd7aca1.jpg
oi_58ef48346d1a0cb3.jpg oi_59027a480205419a.jpg oi_5abec6609b72bc64.jpg oi_5adb80224628efdd.jpg
oi_5b28d21f853379b5.jpg oi_5b2a1b57d2e6e57d.jpg oi_5b6dc495000c7685.jpg oi_5bcfa8439ce56dae.jpg
oi_5c0b36aef2e9764d.jpg oi_5c670607866c28af.jpg oi_5c835863c688d857.jpg oi_5d24572a419d7d0e.jpg
oi_5d554a16ae005891.jpg oi_5dbf40a876f2dbe4.jpg oi_5e11a43dbc9867af.jpg oi_5e930fba78d319f3.jpg
oi_5f0032ffdec1d188.jpg oi_5f373981ff0c6356.jpg oi_5f953a156f41fb9f.jpg oi_5fb6b12c4bdb0a2e.jpg
oi_6089850bd15f3c73.jpg oi_60956f036c0ae9fb.jpg oi_60aadb02550d295c.jpg oi_61bd20eccd6f6b29.jpg
oi_6256b8488333f16f.jpg oi_6277818c4eb7e24a.jpg oi_63e0c1ca4d457267.jpg oi_649edff0d836279b.jpg
oi_6503b01495948349.jpg oi_6516c5808c93b83f.jpg oi_65d97aad1f688054.jpg oi_6612c062cba3ab81.jpg
oi_6662c5567c454d63.jpg oi_66893612dbc46980.jpg oi_66dd523a691cd457.jpg oi_66e10fbf4634fc58.jpg
oi_67a85f819c805f84.jpg oi_68098684d620bcc4.jpg oi_68e2af4d5e31d927.jpg oi_6981c1d8e55dde72.jpg
oi_6a0bc472098cb90a.jpg oi_6a81129f2b101522.jpg oi_6aa241d2de438a2d.jpg oi_6ab9e0bd9a635d6e.jpg
oi_6ac38255ee56b1d7.jpg oi_6bb4c7305640bd2e.jpg oi_6c9802aec7cf747d.jpg oi_6e4cd3c527e66c4a.jpg
oi_6e64214c1bbd9956.jpg oi_6f5ddf7f324df040.jpg oi_6fce6f21715f5aca.jpg oi_70662de30dc4bec0.jpg
oi_708000732cad67d6.jpg oi_71b7a6cb28248577.jpg oi_71db8bc3b77fe137.jpg oi_7201d9dbd3d8f4d5.jpg
oi_72310d83687d0bfe.jpg oi_72e7742b833e5544.jpg oi_74d03fd5acf28de8.jpg oi_757a10f9ec9503af.jpg
oi_760cd0514fafeaf7.jpg oi_761e40c49ddd13ba.jpg oi_76aa5be0745ad2b9.jpg oi_772a6ca73bb4ef54.jpg
oi_78d5e3d9cb3557cd.jpg oi_78dd7745cdd0a5cb.jpg oi_79233c444009079f.jpg oi_799366d80b824ddc.jpg
oi_7a1396405f071d8d.jpg oi_7a19c6736cfc3ce9.jpg oi_7bc9a81e0d59bb93.jpg oi_7c84acb831a60567.jpg
oi_7cb13862750ce05a.jpg oi_7e2756291b346c68.jpg oi_7ebbce584a2c900c.jpg oi_7f8b6d371ecf2d4a.jpg
oi_802224a6d7c9e609.jpg oi_8062d629abed5a3c.jpg oi_808f194f9a863fe8.jpg oi_8092d61bbb343e20.jpg
oi_80a756d750a89f49.jpg oi_8293e083375072ed.jpg oi_831f04c7b16ad888.jpg oi_83644e063a1a9309.jpg
oi_839cb28a3dc890b4.jpg oi_83f2ab2a212bf931.jpg oi_849c7a297e40edc5.jpg oi_84cb69910ec37a21.jpg
oi_84fe1ec39ac17a19.jpg oi_85211aa80547d052.jpg oi_85a576810d506d48.jpg oi_85e64d282a649dfc.jpg
oi_870eb1cdddbcce5a.jpg oi_87307ceb82922add.jpg oi_8881ccbbd97c1d46.jpg oi_8900150c0ff9ff73.jpg
oi_890e5ca511c1c36b.jpg oi_898b3a5cb89c8e2f.jpg oi_89b7a64f214ebce5.jpg oi_89cf37f302c033ff.jpg
oi_8a195e7e4803c5d9.jpg oi_8a5b8c168d8b19c5.jpg oi_8a6545ec6dbeeb38.jpg oi_8b58b8ad481e0c3a.jpg
oi_8bd3be545763be14.jpg oi_8d2e578c242ab5c3.jpg oi_8d4a3c93093ed6c9.jpg oi_8d839161800f3210.jpg
oi_8df6d0760f84982e.jpg oi_8e80ff0b234aea2e.jpg oi_8eb0b5c13957d034.jpg oi_8f11d290fbc94a02.jpg
oi_8f3363a17b08ca05.jpg oi_8f5424261880096f.jpg oi_9050daa84894f78d.jpg oi_91433e4915992f5b.jpg
oi_91bf8ff0e12259b8.jpg oi_91cc78e93d35fbd8.jpg oi_9322f99da2916483.jpg oi_938ba42e8411c4c1.jpg
oi_9395415e775aa220.jpg oi_9450e42b914b0fc1.jpg oi_94d4d7d279b759c7.jpg oi_9563bb27b781816c.jpg
oi_956959690dcc511a.jpg oi_9572932191e7dd67.jpg oi_957656f2c142ee17.jpg oi_95cc79610c2f5f3c.jpg
oi_966bf78ef09ad18b.jpg oi_96a21997c03df770.jpg oi_97d847c51d692d86.jpg oi_97eb8a86a2a442eb.jpg
oi_9842b0598fc2acde.jpg oi_99dba255e8b506df.jpg oi_9b8249ad59cd6ab4.jpg oi_9c431340cfdd3f74.jpg
oi_9c7ea74cee59d5da.jpg oi_9c857c924da61a51.jpg oi_9e5ff48ce04d4b04.jpg oi_9f1ad1e59dbbe9ab.jpg
oi_a1b962c6d7afc597.jpg oi_a226a22c866e0b4d.jpg oi_a22c5876543a26d0.jpg oi_a231e0d497f1764a.jpg
oi_a32e6f83554b1629.jpg oi_a3f8b6109350fb9d.jpg oi_a49aeebe055c31fc.jpg oi_a4fa7af8ea03e477.jpg
oi_a54b44ef14b7f4bf.jpg oi_a5e8777a4b431c70.jpg oi_a785abc817534f99.jpg oi_a7af4601c563d1b4.jpg
oi_a7b4294f9b389631.jpg oi_a80d624f96009704.jpg oi_a814d70ac2a4fc2f.jpg oi_a844ec00ad8d71cd.jpg
oi_a8aa44dc4044f25c.jpg oi_a91d6918906f9683.jpg oi_a96e5c1a473ca702.jpg oi_a9ae8950d2edd0f5.jpg
oi_aa8fc44abcde8847.jpg oi_ab7ce795b1a9cf05.jpg oi_ab7fc33180c50ceb.jpg oi_abae5334ee2ad61d.jpg
oi_ac142e75181da13e.jpg oi_ac1db44eee6c9d46.jpg oi_ac8609a23d72d0c8.jpg oi_aca6f395cc8ec8ee.jpg
oi_acb4e65d8ce607e2.jpg oi_ace24c66360346e7.jpg oi_ad3aa97adfb25729.jpg oi_ad3e4cfdd6b724d8.jpg
oi_ad4902e89a8909a5.jpg oi_ade4ef03376e286f.jpg oi_adfb815b4503e0e6.jpg oi_aeb293af4d94d665.jpg
oi_afadbeb981db64c9.jpg oi_b1f8861c94a00d8c.jpg oi_b32b30eab0a6a322.jpg oi_b47b84e1c047620d.jpg
oi_b4be63ea711a3737.jpg oi_b6be6ceeb3fc8e8e.jpg oi_b6c3ca4d526b11d4.jpg oi_b6e2ff26a4f26301.jpg
oi_b7364f2be6a7f65e.jpg oi_b756feb79b5240a5.jpg oi_b7a8c9772605dba4.jpg oi_b7aebc8d24bd72aa.jpg
oi_b7d1c6764fb72942.jpg oi_b7e64a96add4ae66.jpg oi_b93e7f34fbe185cd.jpg oi_bb2e3146aa1cbf1a.jpg
oi_bb2e35c9309dca5d.jpg oi_bc11312aa0c3253a.jpg oi_bcae83dd08520316.jpg oi_bd65790633abe6bc.jpg
oi_bdb5295eb22432df.jpg oi_be22e8f212eb9fa5.jpg oi_be63a5093c22de90.jpg oi_be7f058d55e03694.jpg
oi_be95bbc7becb1f1c.jpg oi_bfe51e1acb3b6a81.jpg oi_c01faf9826c4ded2.jpg oi_c0d5907640b8a1e4.jpg
oi_c18c3a20d4bec9dd.jpg oi_c2999dd19b85de61.jpg oi_c2a0f81064f0b92a.jpg oi_c2f960886f322b02.jpg
oi_c2fa42287fbcb21f.jpg oi_c460563c7cc35acd.jpg oi_c67bde046e9e57f2.jpg oi_c703fcf3d74d676e.jpg
oi_c70467d923c7328f.jpg oi_c726d838906b361d.jpg oi_c7a50982dae49763.jpg oi_c8b34887a8768438.jpg
oi_c92b9fd1a8766238.jpg oi_c9bf287415624b87.jpg oi_ca3180212ef75217.jpg oi_ca7d7826cb54ad80.jpg
oi_ca86c81585a079e8.jpg oi_cb1d603597f7fd67.jpg oi_cb85906d07924169.jpg oi_cb92262607ba3365.jpg
oi_ccbbc005874eb77b.jpg oi_ccfc21f0187cc882.jpg oi_cd97edd3e538f40e.jpg oi_cdcc7aed731b1090.jpg
oi_ce82bea042983427.jpg oi_cf002833b030dac7.jpg oi_cf2a6926c1215d7e.jpg oi_cf6cb4ccf3605bad.jpg
oi_d0d9c9ff6448a32d.jpg oi_d11f56aa5d7a9cf4.jpg oi_d1709c2ba39fb7f6.jpg oi_d1c784f544200912.jpg
oi_d1f476d6469533ed.jpg oi_d3b4cd9973db32e3.jpg oi_d3fc6379920f42c2.jpg oi_d5549214b00988c0.jpg
oi_d569ab32f02f0da8.jpg oi_d60ec7463bbef593.jpg oi_d6e30e6e1564407b.jpg oi_d70ba060d87a2573.jpg
oi_d7ec0673d218e822.jpg oi_d8cb267193521602.jpg oi_d8d713674373189b.jpg oi_d91ac80a32f7a053.jpg
oi_d989a46962f1e1ad.jpg oi_dc03432a56f9a833.jpg oi_dc42217961a25d37.jpg oi_dccb16208529425d.jpg
oi_dd07aff75204cb15.jpg oi_dd218def778c7e17.jpg oi_deab2a80fe0f9b23.jpg oi_e03c5e377489d728.jpg
oi_e0b36781d43173ce.jpg oi_e1fb4e3447badd8f.jpg oi_e4a233a2062fe721.jpg oi_e51a4fb343ffc402.jpg
oi_e53a44b16a41afb5.jpg oi_e595eb939270fb05.jpg oi_e67e96e9fb49f1cc.jpg oi_e72e5f50975783e4.jpg
oi_e73e508203861012.jpg oi_e7c29713668bfbd7.jpg oi_e7f556e5167b8a1a.jpg oi_e8d312530b1904a7.jpg
oi_e9233338d45de7ec.jpg oi_e9421b9e7b3abcc3.jpg oi_e99949f5aba2357d.jpg oi_eac3b7534d590a0d.jpg
oi_eac3cae453aed59f.jpg oi_ec1f5dd8db133612.jpg oi_ecfccca39bd642b6.jpg oi_ee32b6dbc8e67f35.jpg
oi_f0432c0e74cc2a2a.jpg oi_f22d98d71fa4ee4a.jpg oi_f260ca1651c760da.jpg oi_f3b7ae59812b1ff7.jpg
oi_f4081f4ba208771a.jpg oi_f42051075dc7cc15.jpg oi_f57b6d9cdcc396d6.jpg oi_f6635b7688d3356a.jpg
oi_f67b58a844885a06.jpg oi_f6b6b65c25344759.jpg oi_f6f5a4430115ed10.jpg oi_f7e129c582209032.jpg
oi_f9608d55688e7733.jpg oi_f9ae29f9202608cd.jpg oi_f9bdea9f8ab696a2.jpg oi_faa8bb37e9818b0a.jpg
oi_fabf2f78ca311955.jpg oi_fb31d55b4b9ae8bf.jpg oi_fb4cd766c218666d.jpg oi_fbb61f53681d7494.jpg
oi_fc527526a790478f.jpg oi_fcba8f8612bc1b93.jpg oi_fd17aa0e39f40ba3.jpg oi_fe4a4d55f60ee669.jpg
oi_fe7cc2aa609d8d84.jpg ugr_knife_01190.jpg ugr_knife_01192.jpg ugr_knife_01193.jpg
ugr_knife_01195.jpg ugr_knife_01196.jpg ugr_knife_01197.jpg ugr_knife_01198.jpg
ugr_knife_01199.jpg ugr_knife_01200.jpg ugr_knife_01202.jpg ugr_knife_01204.jpg
ugr_knife_01205.jpg ugr_knife_01209.jpg ugr_knife_01210.jpg ugr_knife_01213.jpg
ugr_knife_01214.jpg ugr_knife_01215.jpg ugr_knife_01216.jpg ugr_knife_01218.jpg
ugr_knife_01219.jpg ugr_knife_01220.jpg ugr_knife_01222.jpg ugr_knife_01223.jpg
ugr_knife_01224.jpg ugr_knife_01225.jpg ugr_knife_01227.jpg ugr_knife_01228.jpg
ugr_knife_01230.jpg ugr_knife_01231.jpg ugr_knife_01232.jpg ugr_knife_01233.jpg
ugr_knife_01234.jpg ugr_knife_01235.jpg ugr_knife_01236.jpg ugr_knife_01237.jpg
ugr_knife_01239.jpg ugr_knife_01240.jpg ugr_knife_01243.jpg ugr_knife_01244.jpg
ugr_knife_01246.jpg ugr_knife_01248.jpg ugr_knife_01249.jpg ugr_knife_01250.jpg
ugr_knife_01251.jpg ugr_knife_01252.jpg ugr_knife_01253.jpg ugr_knife_01257.jpg
ugr_knife_01259.jpg ugr_knife_01261.jpg ugr_knife_01262.jpg ugr_knife_01263.jpg
ugr_knife_01264.jpg ugr_knife_01266.jpg ugr_knife_01267.jpg ugr_knife_01269.jpg
ugr_knife_01270.jpg ugr_knife_01271.jpg ugr_knife_01272.jpg ugr_knife_01273.jpg
ugr_knife_01274.jpg ugr_knife_01275.jpg ugr_knife_01276.jpg ugr_knife_01277.jpg
ugr_knife_01278.jpg ugr_knife_01279.jpg ugr_knife_01280.jpg ugr_knife_01282.jpg
ugr_knife_01284.jpg ugr_knife_01285.jpg ugr_knife_01286.jpg ugr_knife_01287.jpg
ugr_knife_01289.jpg ugr_knife_01290.jpg ugr_knife_01292.jpg ugr_knife_01296.jpg
ugr_knife_01297.jpg ugr_knife_01298.jpg ugr_knife_01300.jpg ugr_knife_01301.jpg
ugr_knife_01302.jpg ugr_knife_01305.jpg ugr_knife_01306.jpg ugr_knife_01307.jpg
ugr_knife_01308.jpg ugr_knife_01309.jpg ugr_knife_01310.jpg ugr_knife_01311.jpg
ugr_knife_01312.jpg ugr_knife_01313.jpg ugr_knife_01314.jpg ugr_knife_01315.jpg
ugr_knife_01316.jpg ugr_knife_01317.jpg ugr_knife_01320.jpg ugr_knife_01322.jpg
ugr_knife_01323.jpg ugr_knife_01324.jpg ugr_knife_01326.jpg ugr_knife_01329.jpg
ugr_knife_01330.jpg ugr_knife_01331.jpg ugr_knife_01332.jpg ugr_knife_01333.jpg
ugr_knife_01334.jpg ugr_knife_01335.jpg ugr_knife_01336.jpg ugr_knife_01338.jpg
ugr_knife_01339.jpg ugr_knife_01340.jpg ugr_knife_01341.jpg ugr_knife_01343.jpg
ugr_knife_01344.jpg ugr_knife_01346.jpg ugr_knife_01348.jpg ugr_knife_01349.jpg
ugr_knife_01351.jpg ugr_knife_01353.jpg ugr_knife_01355.jpg ugr_knife_01356.jpg
ugr_knife_01357.jpg ugr_knife_01360.jpg ugr_knife_01363.jpg ugr_knife_01364.jpg
ugr_knife_01366.jpg ugr_knife_01368.jpg ugr_knife_01369.jpg ugr_knife_01371.jpg
ugr_knife_01372.jpg ugr_knife_01376.jpg ugr_knife_01377.jpg ugr_knife_01378.jpg
ugr_knife_01379.jpg ugr_knife_01380.jpg ugr_knife_01381.jpg ugr_knife_01382.jpg
ugr_knife_01383.jpg ugr_knife_01384.jpg ugr_knife_01385.jpg ugr_knife_01387.jpg
ugr_knife_01388.jpg ugr_knife_01390.jpg ugr_knife_01391.jpg ugr_knife_01393.jpg
ugr_knife_01394.jpg ugr_knife_01396.jpg ugr_knife_01401.jpg ugr_knife_01402.jpg
ugr_knife_01403.jpg ugr_knife_01404.jpg ugr_knife_01405.jpg ugr_knife_01406.jpg
ugr_knife_01407.jpg ugr_knife_01408.jpg ugr_knife_01409.jpg ugr_knife_01410.jpg
ugr_knife_01411.jpg ugr_knife_01412.jpg ugr_knife_01413.jpg ugr_knife_01414.jpg
ugr_knife_01415.jpg ugr_knife_01416.jpg ugr_knife_01417.jpg ugr_knife_01418.jpg
ugr_knife_01420.jpg ugr_knife_01421.jpg ugr_knife_01422.jpg ugr_knife_01423.jpg
ugr_knife_01424.jpg ugr_knife_01425.jpg ugr_knife_01427.jpg ugr_knife_01428.jpg
ugr_knife_01431.jpg ugr_knife_01433.jpg ugr_knife_01435.jpg ugr_knife_01436.jpg
ugr_knife_01437.jpg ugr_knife_01439.jpg ugr_knife_01441.jpg ugr_knife_01442.jpg
ugr_knife_01444.jpg ugr_knife_01445.jpg ugr_knife_01446.jpg ugr_knife_01449.jpg
ugr_knife_01450.jpg ugr_knife_01451.jpg ugr_knife_01453.jpg ugr_knife_01455.jpg
ugr_knife_01456.jpg ugr_knife_01459.jpg ugr_knife_01461.jpg ugr_knife_01463.jpg
ugr_knife_01464.jpg ugr_knife_01466.jpg ugr_knife_01467.jpg ugr_knife_01470.jpg
ugr_knife_01472.jpg ugr_knife_01473.jpg ugr_knife_01474.jpg ugr_knife_01475.jpg
ugr_knife_01477.jpg ugr_knife_01479.jpg ugr_knife_01480.jpg ugr_knife_01481.jpg
ugr_knife_01482.jpg ugr_knife_01484.jpg ugr_knife_01485.jpg ugr_knife_01486.jpg
ugr_knife_01487.jpg ugr_knife_01488.jpg ugr_knife_01490.jpg ugr_knife_01491.jpg
ugr_knife_01492.jpg ugr_knife_01493.jpg ugr_knife_01497.jpg ugr_knife_01498.jpg
ugr_knife_01499.jpg ugr_knife_01500.jpg ugr_knife_01504.jpg ugr_knife_01505.jpg
ugr_knife_01506.jpg ugr_knife_01508.jpg ugr_knife_01509.jpg ugr_knife_01510.jpg
ugr_knife_01511.jpg ugr_knife_01512.jpg ugr_knife_01513.jpg ugr_knife_01515.jpg
ugr_knife_01516.jpg ugr_knife_01518.jpg ugr_knife_01520.jpg ugr_knife_01521.jpg
ugr_knife_01522.jpg ugr_knife_01523.jpg ugr_knife_01524.jpg ugr_knife_01526.jpg
ugr_knife_01527.jpg ugr_knife_01528.jpg ugr_knife_01529.jpg ugr_knife_01530.jpg
ugr_knife_01531.jpg ugr_knife_01532.jpg ugr_knife_01533.jpg ugr_knife_01535.jpg
ugr_knife_01536.jpg ugr_knife_01537.jpg ugr_knife_01538.jpg ugr_knife_01539.jpg
ugr_knife_01541.jpg ugr_knife_01544.jpg ugr_knife_01546.jpg ugr_knife_01547.jpg
ugr_knife_01548.jpg ugr_knife_01549.jpg ugr_knife_01550.jpg ugr_knife_01551.jpg
ugr_knife_01552.jpg ugr_knife_01553.jpg ugr_knife_01554.jpg ugr_knife_01555.jpg
ugr_knife_01556.jpg ugr_knife_01557.jpg ugr_knife_01558.jpg ugr_knife_01561.jpg
ugr_knife_01563.jpg ugr_knife_01564.jpg ugr_knife_01566.jpg ugr_knife_01568.jpg
ugr_knife_01569.jpg ugr_knife_01570.jpg ugr_knife_01571.jpg ugr_knife_01572.jpg
ugr_knife_01573.jpg ugr_knife_01574.jpg ugr_knife_01575.jpg ugr_knife_01576.jpg
ugr_knife_01577.jpg ugr_knife_01578.jpg ugr_knife_01579.jpg ugr_knife_01580.jpg
ugr_knife_01582.jpg ugr_knife_01584.jpg ugr_knife_01587.jpg ugr_knife_01589.jpg
ugr_knife_01590.jpg ugr_knife_01591.jpg ugr_knife_01593.jpg ugr_knife_01594.jpg
ugr_knife_01595.jpg ugr_knife_01596.jpg ugr_knife_01598.jpg ugr_knife_01600.jpg
ugr_knife_01603.jpg ugr_knife_01604.jpg ugr_knife_01605.jpg ugr_knife_01606.jpg
ugr_knife_01607.jpg ugr_knife_01608.jpg ugr_knife_01609.jpg ugr_knife_01610.jpg
ugr_knife_01612.jpg ugr_knife_01613.jpg ugr_knife_01614.jpg ugr_knife_01615.jpg
ugr_knife_01616.jpg ugr_knife_01617.jpg ugr_knife_01618.jpg ugr_knife_01619.jpg
ugr_knife_01620.jpg ugr_knife_01621.jpg ugr_knife_01622.jpg ugr_knife_01623.jpg
ugr_knife_01625.jpg ugr_knife_01626.jpg ugr_knife_01628.jpg ugr_knife_01629.jpg
ugr_knife_01630.jpg ugr_knife_01631.jpg ugr_knife_01636.jpg ugr_knife_01637.jpg
ugr_knife_01638.jpg ugr_knife_01639.jpg ugr_knife_01640.jpg ugr_knife_01641.jpg
ugr_knife_01642.jpg ugr_knife_01643.jpg ugr_knife_01644.jpg ugr_knife_01645.jpg
ugr_knife_01647.jpg ugr_knife_01649.jpg ugr_knife_01650.jpg ugr_knife_01652.jpg
ugr_knife_01653.jpg ugr_knife_01654.jpg ugr_knife_01656.jpg ugr_knife_01658.jpg
ugr_knife_01659.jpg ugr_knife_01660.jpg ugr_knife_01661.jpg ugr_knife_01662.jpg
ugr_knife_01663.jpg ugr_knife_01664.jpg ugr_knife_01666.jpg ugr_knife_01667.jpg
ugr_knife_01669.jpg ugr_knife_01671.jpg ugr_knife_01672.jpg ugr_knife_01673.jpg
ugr_knife_01674.jpg ugr_knife_01675.jpg ugr_knife_01676.jpg ugr_knife_01677.jpg
ugr_knife_01678.jpg ugr_knife_01679.jpg ugr_knife_01682.jpg ugr_knife_01684.jpg
ugr_knife_01685.jpg ugr_knife_01687.jpg ugr_knife_01689.jpg ugr_knife_01690.jpg
ugr_knife_01692.jpg ugr_knife_01693.jpg ugr_knife_01696.jpg ugr_knife_01698.jpg
ugr_knife_01700.jpg ugr_knife_01701.jpg ugr_knife_01702.jpg ugr_knife_01704.jpg
ugr_knife_01705.jpg ugr_knife_01709.jpg ugr_knife_01710.jpg ugr_knife_01711.jpg
ugr_knife_01712.jpg ugr_knife_01713.jpg ugr_knife_01714.jpg ugr_knife_01715.jpg
ugr_knife_01717.jpg ugr_knife_01719.jpg ugr_knife_01721.jpg ugr_knife_01723.jpg
ugr_knife_01725.jpg ugr_knife_01727.jpg ugr_knife_01728.jpg ugr_knife_01729.jpg
ugr_knife_01730.jpg ugr_knife_01731.jpg ugr_knife_01732.jpg ugr_knife_01733.jpg
ugr_knife_01734.jpg ugr_knife_01738.jpg ugr_knife_01741.jpg ugr_knife_01742.jpg
ugr_knife_01743.jpg ugr_knife_01746.jpg ugr_knife_01747.jpg ugr_knife_01748.jpg
ugr_knife_01749.jpg ugr_knife_01751.jpg ugr_knife_01753.jpg ugr_knife_01754.jpg
ugr_knife_01756.jpg ugr_knife_01757.jpg ugr_knife_01758.jpg ugr_knife_01759.jpg
ugr_knife_01760.jpg ugr_knife_01761.jpg ugr_knife_01762.jpg ugr_knife_01763.jpg
ugr_knife_01765.jpg ugr_knife_01766.jpg ugr_knife_01767.jpg ugr_knife_01768.jpg
ugr_knife_01769.jpg ugr_knife_01772.jpg ugr_knife_01775.jpg ugr_knife_01776.jpg
ugr_knife_01777.jpg ugr_knife_01778.jpg ugr_knife_01779.jpg ugr_knife_01781.jpg
ugr_knife_01782.jpg ugr_knife_01784.jpg ugr_knife_01785.jpg ugr_knife_01786.jpg
ugr_knife_01787.jpg ugr_knife_01788.jpg ugr_knife_01791.jpg ugr_knife_01793.jpg
ugr_knife_01794.jpg ugr_knife_01795.jpg ugr_knife_01796.jpg ugr_knife_01797.jpg
ugr_knife_01798.jpg ugr_knife_01799.jpg ugr_knife_01800.jpg ugr_knife_01802.jpg
ugr_knife_01803.jpg ugr_knife_01804.jpg ugr_knife_01805.jpg ugr_knife_01806.jpg
ugr_knife_01807.jpg ugr_knife_01808.jpg ugr_knife_01809.jpg ugr_knife_01811.jpg
ugr_knife_01812.jpg ugr_knife_01813.jpg ugr_knife_01814.jpg ugr_knife_01815.jpg
ugr_knife_01818.jpg ugr_knife_01819.jpg ugr_knife_01821.jpg ugr_knife_01822.jpg
ugr_knife_01824.jpg ugr_knife_01825.jpg ugr_knife_01826.jpg ugr_knife_01827.jpg
ugr_knife_01828.jpg ugr_knife_01829.jpg ugr_knife_01830.jpg ugr_knife_01831.jpg
ugr_knife_01832.jpg ugr_knife_01834.jpg ugr_knife_01835.jpg ugr_knife_01836.jpg
ugr_knife_01837.jpg ugr_knife_01838.jpg ugr_knife_01839.jpg ugr_knife_01842.jpg
ugr_knife_01844.jpg ugr_knife_01845.jpg ugr_knife_01846.jpg ugr_knife_01848.jpg
ugr_knife_01850.jpg ugr_knife_01851.jpg ugr_knife_01853.jpg ugr_knife_01855.jpg
ugr_knife_01856.jpg ugr_knife_01857.jpg ugr_knife_01858.jpg ugr_knife_01859.jpg
ugr_knife_01863.jpg ugr_knife_01864.jpg ugr_knife_01865.jpg ugr_knife_01866.jpg
ugr_knife_01868.jpg ugr_knife_01869.jpg ugr_knife_01870.jpg ugr_knife_01871.jpg
ugr_knife_01873.jpg ugr_knife_01874.jpg ugr_knife_01876.jpg ugr_knife_01877.jpg
ugr_knife_01878.jpg ugr_knife_01879.jpg ugr_knife_01880.jpg ugr_knife_01881.jpg
ugr_knife_01882.jpg ugr_knife_01883.jpg ugr_knife_01885.jpg ugr_knife_01887.jpg
ugr_knife_01888.jpg ugr_knife_01890.jpg ugr_knife_01892.jpg ugr_knife_01893.jpg
ugr_knife_01894.jpg ugr_knife_01895.jpg ugr_knife_01896.jpg ugr_knife_01897.jpg
ugr_knife_01898.jpg ugr_knife_01899.jpg ugr_knife_01900.jpg ugr_knife_01901.jpg
ugr_knife_01903.jpg ugr_knife_01907.jpg ugr_knife_01908.jpg ugr_knife_01909.jpg
ugr_knife_01910.jpg ugr_knife_01911.jpg ugr_knife_01912.jpg ugr_knife_01913.jpg
ugr_knife_01915.jpg ugr_knife_01916.jpg ugr_knife_01918.jpg ugr_knife_01919.jpg
ugr_knife_01921.jpg ugr_knife_01922.jpg ugr_knife_01923.jpg ugr_knife_01924.jpg
ugr_knife_01925.jpg ugr_knife_01927.jpg ugr_knife_01928.jpg ugr_knife_01929.jpg
ugr_knife_01930.jpg ugr_knife_01931.jpg ugr_knife_01932.jpg ugr_knife_01935.jpg
ugr_knife_01936.jpg ugr_knife_01937.jpg ugr_knife_01938.jpg ugr_knife_01939.jpg
ugr_knife_01940.jpg ugr_knife_01941.jpg ugr_knife_01942.jpg ugr_knife_01944.jpg
ugr_knife_01945.jpg ugr_knife_01946.jpg ugr_knife_01947.jpg ugr_knife_01948.jpg
ugr_knife_01949.jpg ugr_knife_01950.jpg ugr_knife_01951.jpg ugr_knife_01953.jpg
ugr_knife_01954.jpg ugr_knife_01956.jpg ugr_knife_01958.jpg ugr_knife_01959.jpg
ugr_knife_01960.jpg ugr_knife_01961.jpg ugr_knife_01963.jpg ugr_knife_01964.jpg
ugr_knife_01965.jpg ugr_knife_01966.jpg ugr_knife_01967.jpg ugr_knife_01968.jpg
ugr_knife_01969.jpg ugr_knife_01971.jpg ugr_knife_01973.jpg ugr_knife_01974.jpg
ugr_knife_01975.jpg ugr_knife_01976.jpg ugr_knife_01977.jpg ugr_knife_01982.jpg
ugr_knife_01986.jpg ugr_knife_01987.jpg ugr_knife_01989.jpg ugr_knife_01990.jpg
ugr_knife_01991.jpg ugr_knife_01992.jpg ugr_knife_01993.jpg ugr_knife_01994.jpg
ugr_knife_01996.jpg ugr_knife_01997.jpg ugr_knife_01998.jpg ugr_knife_02002.jpg
ugr_knife_02005.jpg ugr_knife_02006.jpg ugr_knife_02007.jpg ugr_knife_02008.jpg
ugr_knife_02010.jpg ugr_knife_02011.jpg ugr_knife_02012.jpg ugr_knife_02013.jpg
ugr_knife_02014.jpg ugr_knife_02015.jpg ugr_knife_02016.jpg ugr_knife_02017.jpg
ugr_knife_02019.jpg ugr_knife_02020.jpg ugr_knife_02021.jpg ugr_knife_02022.jpg
ugr_knife_02023.jpg ugr_knife_02024.jpg ugr_knife_02025.jpg ugr_knife_02027.jpg
ugr_knife_02028.jpg ugr_knife_02030.jpg ugr_knife_02031.jpg ugr_knife_02032.jpg
ugr_knife_02033.jpg ugr_knife_02035.jpg ugr_knife_02036.jpg ugr_knife_02037.jpg
ugr_knife_02038.jpg ugr_knife_02043.jpg ugr_knife_02044.jpg ugr_knife_02045.jpg
ugr_knife_02046.jpg ugr_knife_02047.jpg ugr_knife_02050.jpg ugr_knife_02052.jpg
ugr_knife_02054.jpg ugr_knife_02055.jpg ugr_knife_02056.jpg ugr_knife_02057.jpg
ugr_knife_02058.jpg ugr_knife_02059.jpg ugr_knife_02060.jpg ugr_knife_02061.jpg
ugr_knife_02062.jpg ugr_knife_02063.jpg ugr_knife_02064.jpg ugr_knife_02065.jpg
ugr_knife_02066.jpg ugr_knife_02067.jpg ugr_knife_02070.jpg ugr_knife_02071.jpg
ugr_knife_02073.jpg ugr_knife_02074.jpg ugr_knife_02075.jpg ugr_knife_02076.jpg
ugr_knife_02078.jpg ugr_knife_02079.jpg ugr_knife_02080.jpg ugr_knife_02081.jpg
ugr_knife_02082.jpg ugr_knife_02083.jpg ugr_knife_02084.jpg ugr_knife_02086.jpg
ugr_knife_02087.jpg ugr_knife_02090.jpg ugr_knife_02092.jpg ugr_knife_02093.jpg
ugr_knife_02094.jpg ugr_knife_02098.jpg ugr_knife_02100.jpg ugr_knife_02101.jpg
ugr_knife_02102.jpg ugr_knife_02103.jpg ugr_knife_02104.jpg ugr_knife_02105.jpg
ugr_knife_02106.jpg ugr_knife_02107.jpg ugr_knife_02108.jpg ugr_knife_02109.jpg
ugr_knife_02111.jpg ugr_knife_02113.jpg ugr_knife_02114.jpg ugr_knife_02115.jpg
ugr_knife_02117.jpg ugr_knife_02118.jpg ugr_knife_02119.jpg ugr_knife_02120.jpg
ugr_knife_02121.jpg ugr_knife_02122.jpg ugr_knife_02125.jpg ugr_knife_02126.jpg
ugr_knife_02127.jpg ugr_knife_02129.jpg ugr_knife_02131.jpg ugr_knife_02132.jpg
ugr_knife_02133.jpg ugr_knife_02134.jpg ugr_knife_02135.jpg ugr_knife_02136.jpg
ugr_knife_02137.jpg ugr_knife_02138.jpg ugr_knife_02139.jpg ugr_knife_02142.jpg
ugr_knife_02146.jpg ugr_knife_02147.jpg ugr_knife_02148.jpg ugr_knife_02149.jpg
ugr_knife_02151.jpg ugr_knife_02153.jpg ugr_knife_02154.jpg ugr_knife_02155.jpg
ugr_knife_02156.jpg ugr_pistol_00000.jpg ugr_pistol_00001.jpg ugr_pistol_00002.jpg
ugr_pistol_00003.jpg ugr_pistol_00004.jpg ugr_pistol_00005.jpg ugr_pistol_00007.jpg
ugr_pistol_00008.jpg ugr_pistol_00009.jpg ugr_pistol_00011.jpg ugr_pistol_00014.jpg
ugr_pistol_00015.jpg ugr_pistol_00017.jpg ugr_pistol_00018.jpg ugr_pistol_00020.jpg
ugr_pistol_00022.jpg ugr_pistol_00024.jpg ugr_pistol_00025.jpg ugr_pistol_00026.jpg
ugr_pistol_00028.jpg ugr_pistol_00029.jpg ugr_pistol_00030.jpg ugr_pistol_00033.jpg
ugr_pistol_00034.jpg ugr_pistol_00036.jpg ugr_pistol_00037.jpg ugr_pistol_00038.jpg
ugr_pistol_00040.jpg ugr_pistol_00041.jpg ugr_pistol_00042.jpg ugr_pistol_00043.jpg
ugr_pistol_00046.jpg ugr_pistol_00047.jpg ugr_pistol_00048.jpg ugr_pistol_00049.jpg
ugr_pistol_00050.jpg ugr_pistol_00052.jpg ugr_pistol_00053.jpg ugr_pistol_00054.jpg
ugr_pistol_00055.jpg ugr_pistol_00056.jpg ugr_pistol_00058.jpg ugr_pistol_00060.jpg
ugr_pistol_00063.jpg ugr_pistol_00064.jpg ugr_pistol_00065.jpg ugr_pistol_00067.jpg
ugr_pistol_00068.jpg ugr_pistol_00069.jpg ugr_pistol_00070.jpg ugr_pistol_00071.jpg
ugr_pistol_00072.jpg ugr_pistol_00073.jpg ugr_pistol_00074.jpg ugr_pistol_00075.jpg
ugr_pistol_00076.jpg ugr_pistol_00077.jpg ugr_pistol_00078.jpg ugr_pistol_00079.jpg
ugr_pistol_00080.jpg ugr_pistol_00081.jpg ugr_pistol_00082.jpg ugr_pistol_00084.jpg
ugr_pistol_00087.jpg ugr_pistol_00089.jpg ugr_pistol_00090.jpg ugr_pistol_00091.jpg
ugr_pistol_00092.jpg ugr_pistol_00094.jpg ugr_pistol_00095.jpg ugr_pistol_00096.jpg
ugr_pistol_00097.jpg ugr_pistol_00099.jpg ugr_pistol_00100.jpg ugr_pistol_00101.jpg
ugr_pistol_00102.jpg ugr_pistol_00103.jpg ugr_pistol_00104.jpg ugr_pistol_00105.jpg
ugr_pistol_00106.jpg ugr_pistol_00107.jpg ugr_pistol_00110.jpg ugr_pistol_00111.jpg
ugr_pistol_00112.jpg ugr_pistol_00113.jpg ugr_pistol_00114.jpg ugr_pistol_00115.jpg
ugr_pistol_00117.jpg ugr_pistol_00118.jpg ugr_pistol_00119.jpg ugr_pistol_00120.jpg
ugr_pistol_00122.jpg ugr_pistol_00123.jpg ugr_pistol_00125.jpg ugr_pistol_00126.jpg
ugr_pistol_00129.jpg ugr_pistol_00130.jpg ugr_pistol_00131.jpg ugr_pistol_00134.jpg
ugr_pistol_00135.jpg ugr_pistol_00136.jpg ugr_pistol_00138.jpg ugr_pistol_00140.jpg
ugr_pistol_00141.jpg ugr_pistol_00142.jpg ugr_pistol_00147.jpg ugr_pistol_00148.jpg
ugr_pistol_00149.jpg ugr_pistol_00152.jpg ugr_pistol_00153.jpg ugr_pistol_00154.jpg
ugr_pistol_00158.jpg ugr_pistol_00159.jpg ugr_pistol_00160.jpg ugr_pistol_00161.jpg
ugr_pistol_00163.jpg ugr_pistol_00164.jpg ugr_pistol_00165.jpg ugr_pistol_00166.jpg
ugr_pistol_00167.jpg ugr_pistol_00169.jpg ugr_pistol_00171.jpg ugr_pistol_00172.jpg
ugr_pistol_00174.jpg ugr_pistol_00175.jpg ugr_pistol_00177.jpg ugr_pistol_00178.jpg
ugr_pistol_00181.jpg ugr_pistol_00183.jpg ugr_pistol_00185.jpg ugr_pistol_00186.jpg
ugr_pistol_00188.jpg ugr_pistol_00189.jpg ugr_pistol_00190.jpg ugr_pistol_00191.jpg
ugr_pistol_00192.jpg ugr_pistol_00193.jpg ugr_pistol_00195.jpg ugr_pistol_00196.jpg
ugr_pistol_00198.jpg ugr_pistol_00199.jpg ugr_pistol_00200.jpg ugr_pistol_00202.jpg
ugr_pistol_00205.jpg ugr_pistol_00207.jpg ugr_pistol_00209.jpg ugr_pistol_00210.jpg
ugr_pistol_00211.jpg ugr_pistol_00212.jpg ugr_pistol_00213.jpg ugr_pistol_00214.jpg
ugr_pistol_00216.jpg ugr_pistol_00217.jpg ugr_pistol_00219.jpg ugr_pistol_00221.jpg
ugr_pistol_00224.jpg ugr_pistol_00225.jpg ugr_pistol_00228.jpg ugr_pistol_00229.jpg
ugr_pistol_00230.jpg ugr_pistol_00231.jpg ugr_pistol_00233.jpg ugr_pistol_00234.jpg
ugr_pistol_00235.jpg ugr_pistol_00237.jpg ugr_pistol_00239.jpg ugr_pistol_00240.jpg
ugr_pistol_00241.jpg ugr_pistol_00242.jpg ugr_pistol_00243.jpg ugr_pistol_00247.jpg
ugr_pistol_00249.jpg ugr_pistol_00250.jpg ugr_pistol_00253.jpg ugr_pistol_00256.jpg
ugr_pistol_00257.jpg ugr_pistol_00258.jpg ugr_pistol_00259.jpg ugr_pistol_00261.jpg
ugr_pistol_00262.jpg ugr_pistol_00263.jpg ugr_pistol_00265.jpg ugr_pistol_00266.jpg
ugr_pistol_00267.jpg ugr_pistol_00268.jpg ugr_pistol_00269.jpg ugr_pistol_00270.jpg
ugr_pistol_00273.jpg ugr_pistol_00274.jpg ugr_pistol_00275.jpg ugr_pistol_00276.jpg
ugr_pistol_00277.jpg ugr_pistol_00279.jpg ugr_pistol_00280.jpg ugr_pistol_00281.jpg
ugr_pistol_00283.jpg ugr_pistol_00284.jpg ugr_pistol_00287.jpg ugr_pistol_00288.jpg
ugr_pistol_00289.jpg ugr_pistol_00290.jpg ugr_pistol_00291.jpg ugr_pistol_00292.jpg
ugr_pistol_00293.jpg ugr_pistol_00294.jpg ugr_pistol_00295.jpg ugr_pistol_00296.jpg
ugr_pistol_00298.jpg ugr_pistol_00299.jpg ugr_pistol_00300.jpg ugr_pistol_00301.jpg
ugr_pistol_00302.jpg ugr_pistol_00303.jpg ugr_pistol_00304.jpg ugr_pistol_00305.jpg
ugr_pistol_00306.jpg ugr_pistol_00308.jpg ugr_pistol_00309.jpg ugr_pistol_00310.jpg
ugr_pistol_00312.jpg ugr_pistol_00313.jpg ugr_pistol_00316.jpg ugr_pistol_00318.jpg
ugr_pistol_00319.jpg ugr_pistol_00320.jpg ugr_pistol_00322.jpg ugr_pistol_00324.jpg
ugr_pistol_00325.jpg ugr_pistol_00326.jpg ugr_pistol_00327.jpg ugr_pistol_00328.jpg
ugr_pistol_00330.jpg ugr_pistol_00331.jpg ugr_pistol_00335.jpg ugr_pistol_00338.jpg
ugr_pistol_00339.jpg ugr_pistol_00340.jpg ugr_pistol_00341.jpg ugr_pistol_00342.jpg
ugr_pistol_00343.jpg ugr_pistol_00344.jpg ugr_pistol_00345.jpg ugr_pistol_00346.jpg
ugr_pistol_00347.jpg ugr_pistol_00349.jpg ugr_pistol_00350.jpg ugr_pistol_00352.jpg
ugr_pistol_00353.jpg ugr_pistol_00356.jpg ugr_pistol_00357.jpg ugr_pistol_00358.jpg
ugr_pistol_00360.jpg ugr_pistol_00361.jpg ugr_pistol_00365.jpg ugr_pistol_00366.jpg
ugr_pistol_00367.jpg ugr_pistol_00368.jpg ugr_pistol_00369.jpg ugr_pistol_00370.jpg
ugr_pistol_00371.jpg ugr_pistol_00372.jpg ugr_pistol_00373.jpg ugr_pistol_00374.jpg
ugr_pistol_00375.jpg ugr_pistol_00376.jpg ugr_pistol_00378.jpg ugr_pistol_00380.jpg
ugr_pistol_00381.jpg ugr_pistol_00382.jpg ugr_pistol_00384.jpg ugr_pistol_00387.jpg
ugr_pistol_00388.jpg ugr_pistol_00389.jpg ugr_pistol_00392.jpg ugr_pistol_00393.jpg
ugr_pistol_00394.jpg ugr_pistol_00396.jpg ugr_pistol_00397.jpg ugr_pistol_00399.jpg
ugr_pistol_00400.jpg ugr_pistol_00401.jpg ugr_pistol_00402.jpg ugr_pistol_00405.jpg
ugr_pistol_00406.jpg ugr_pistol_00407.jpg ugr_pistol_00409.jpg ugr_pistol_00410.jpg
ugr_pistol_00411.jpg ugr_pistol_00412.jpg ugr_pistol_00413.jpg ugr_pistol_00414.jpg
ugr_pistol_00415.jpg ugr_pistol_00416.jpg ugr_pistol_00420.jpg ugr_pistol_00421.jpg
ugr_pistol_00424.jpg ugr_pistol_00425.jpg ugr_pistol_00426.jpg ugr_pistol_00428.jpg
ugr_pistol_00429.jpg ugr_pistol_00430.jpg ugr_pistol_00431.jpg ugr_pistol_00432.jpg
ugr_pistol_00433.jpg ugr_pistol_00434.jpg ugr_pistol_00435.jpg ugr_pistol_00436.jpg
ugr_pistol_00437.jpg ugr_pistol_00438.jpg ugr_pistol_00440.jpg ugr_pistol_00441.jpg
ugr_pistol_00444.jpg ugr_pistol_00446.jpg ugr_pistol_00448.jpg ugr_pistol_00449.jpg
ugr_pistol_00450.jpg ugr_pistol_00451.jpg ugr_pistol_00452.jpg ugr_pistol_00453.jpg
ugr_pistol_00455.jpg ugr_pistol_00456.jpg ugr_pistol_00460.jpg ugr_pistol_00462.jpg
ugr_pistol_00463.jpg ugr_pistol_00464.jpg ugr_pistol_00465.jpg ugr_pistol_00466.jpg
ugr_pistol_00467.jpg ugr_pistol_00468.jpg ugr_pistol_00469.jpg ugr_pistol_00470.jpg
ugr_pistol_00473.jpg ugr_pistol_00474.jpg ugr_pistol_00477.jpg ugr_pistol_00478.jpg
ugr_pistol_00479.jpg ugr_pistol_00480.jpg ugr_pistol_00481.jpg ugr_pistol_00482.jpg
ugr_pistol_00485.jpg ugr_pistol_00487.jpg ugr_pistol_00489.jpg ugr_pistol_00490.jpg
ugr_pistol_00491.jpg ugr_pistol_00492.jpg ugr_pistol_00493.jpg ugr_pistol_00495.jpg
ugr_pistol_00496.jpg ugr_pistol_00497.jpg ugr_pistol_00498.jpg ugr_pistol_00499.jpg
ugr_pistol_00501.jpg ugr_pistol_00502.jpg ugr_pistol_00503.jpg ugr_pistol_00504.jpg
ugr_pistol_00505.jpg ugr_pistol_00506.jpg ugr_pistol_00507.jpg ugr_pistol_00509.jpg
ugr_pistol_00511.jpg ugr_pistol_00512.jpg ugr_pistol_00513.jpg ugr_pistol_00514.jpg
ugr_pistol_00516.jpg ugr_pistol_00517.jpg ugr_pistol_00518.jpg ugr_pistol_00519.jpg
ugr_pistol_00520.jpg ugr_pistol_00526.jpg ugr_pistol_00527.jpg ugr_pistol_00528.jpg
ugr_pistol_00530.jpg ugr_pistol_00531.jpg ugr_pistol_00532.jpg ugr_pistol_00533.jpg
ugr_pistol_00535.jpg ugr_pistol_00537.jpg ugr_pistol_00538.jpg ugr_pistol_00541.jpg
ugr_pistol_00542.jpg ugr_pistol_00544.jpg ugr_pistol_00545.jpg ugr_pistol_00546.jpg
ugr_pistol_00547.jpg ugr_pistol_00549.jpg ugr_pistol_00550.jpg ugr_pistol_00551.jpg
ugr_pistol_00552.jpg ugr_pistol_00553.jpg ugr_pistol_00554.jpg ugr_pistol_00555.jpg
ugr_pistol_00556.jpg ugr_pistol_00560.jpg ugr_pistol_00561.jpg ugr_pistol_00562.jpg
ugr_pistol_00564.jpg ugr_pistol_00565.jpg ugr_pistol_00567.jpg ugr_pistol_00568.jpg
ugr_pistol_00569.jpg ugr_pistol_00570.jpg ugr_pistol_00571.jpg ugr_pistol_00572.jpg
ugr_pistol_00574.jpg ugr_pistol_00575.jpg ugr_pistol_00576.jpg ugr_pistol_00577.jpg
ugr_pistol_00579.jpg ugr_pistol_00580.jpg ugr_pistol_00581.jpg ugr_pistol_00582.jpg
ugr_pistol_00584.jpg ugr_pistol_00585.jpg ugr_pistol_00586.jpg ugr_pistol_00588.jpg
ugr_pistol_00589.jpg ugr_pistol_00590.jpg ugr_pistol_00591.jpg ugr_pistol_00592.jpg
ugr_pistol_00593.jpg ugr_pistol_00594.jpg ugr_pistol_00595.jpg ugr_pistol_00596.jpg
ugr_pistol_00597.jpg ugr_pistol_00598.jpg ugr_pistol_00599.jpg ugr_pistol_00600.jpg
ugr_pistol_00603.jpg ugr_pistol_00604.jpg ugr_pistol_00607.jpg ugr_pistol_00612.jpg
ugr_pistol_00613.jpg ugr_pistol_00615.jpg ugr_pistol_00616.jpg ugr_pistol_00617.jpg
ugr_pistol_00618.jpg ugr_pistol_00619.jpg ugr_pistol_00620.jpg ugr_pistol_00621.jpg
ugr_pistol_00622.jpg ugr_pistol_00623.jpg ugr_pistol_00624.jpg ugr_pistol_00625.jpg
ugr_pistol_00626.jpg ugr_pistol_00627.jpg ugr_pistol_00628.jpg ugr_pistol_00629.jpg
ugr_pistol_00630.jpg ugr_pistol_00632.jpg ugr_pistol_00634.jpg ugr_pistol_00636.jpg
ugr_pistol_00638.jpg ugr_pistol_00640.jpg ugr_pistol_00641.jpg ugr_pistol_00643.jpg
ugr_pistol_00645.jpg ugr_pistol_00646.jpg ugr_pistol_00649.jpg ugr_pistol_00650.jpg
ugr_pistol_00651.jpg ugr_pistol_00653.jpg ugr_pistol_00654.jpg ugr_pistol_00655.jpg
ugr_pistol_00656.jpg ugr_pistol_00659.jpg ugr_pistol_00660.jpg ugr_pistol_00661.jpg
ugr_pistol_00662.jpg ugr_pistol_00663.jpg ugr_pistol_00664.jpg ugr_pistol_00665.jpg
ugr_pistol_00667.jpg ugr_pistol_00668.jpg ugr_pistol_00671.jpg ugr_pistol_00672.jpg
ugr_pistol_00673.jpg ugr_pistol_00675.jpg ugr_pistol_00676.jpg ugr_pistol_00677.jpg
ugr_pistol_00678.jpg ugr_pistol_00680.jpg ugr_pistol_00681.jpg ugr_pistol_00683.jpg
ugr_pistol_00686.jpg ugr_pistol_00687.jpg ugr_pistol_00688.jpg ugr_pistol_00690.jpg
ugr_pistol_00692.jpg ugr_pistol_00693.jpg ugr_pistol_00694.jpg ugr_pistol_00695.jpg
ugr_pistol_00697.jpg ugr_pistol_00699.jpg ugr_pistol_00700.jpg ugr_pistol_00701.jpg
ugr_pistol_00705.jpg ugr_pistol_00707.jpg ugr_pistol_00711.jpg ugr_pistol_00712.jpg
ugr_pistol_00713.jpg ugr_pistol_00714.jpg ugr_pistol_00715.jpg ugr_pistol_00716.jpg
ugr_pistol_00717.jpg ugr_pistol_00718.jpg ugr_pistol_00719.jpg ugr_pistol_00720.jpg
ugr_pistol_00721.jpg ugr_pistol_00722.jpg ugr_pistol_00724.jpg ugr_pistol_00725.jpg
ugr_pistol_00727.jpg ugr_pistol_00728.jpg ugr_pistol_00729.jpg ugr_pistol_00730.jpg
ugr_pistol_00731.jpg ugr_pistol_00732.jpg ugr_pistol_00734.jpg ugr_pistol_00736.jpg
ugr_pistol_00738.jpg ugr_pistol_00739.jpg ugr_pistol_00740.jpg ugr_pistol_00741.jpg
ugr_pistol_00742.jpg ugr_pistol_00743.jpg ugr_pistol_00744.jpg ugr_pistol_00745.jpg
ugr_pistol_00746.jpg ugr_pistol_00747.jpg ugr_pistol_00748.jpg ugr_pistol_00749.jpg
ugr_pistol_00750.jpg ugr_pistol_00751.jpg ugr_pistol_00752.jpg ugr_pistol_00753.jpg
ugr_pistol_00754.jpg ugr_pistol_00755.jpg ugr_pistol_00756.jpg ugr_pistol_00757.jpg
ugr_pistol_00758.jpg ugr_pistol_00759.jpg ugr_pistol_00760.jpg ugr_pistol_00761.jpg
ugr_pistol_00762.jpg ugr_pistol_00763.jpg ugr_pistol_00767.jpg ugr_pistol_00768.jpg
ugr_pistol_00769.jpg ugr_pistol_00770.jpg ugr_pistol_00773.jpg ugr_pistol_00774.jpg
ugr_pistol_00775.jpg ugr_pistol_00776.jpg ugr_pistol_00777.jpg ugr_pistol_00778.jpg
ugr_pistol_00779.jpg ugr_pistol_00780.jpg ugr_pistol_00781.jpg ugr_pistol_00782.jpg
ugr_pistol_00783.jpg ugr_pistol_00784.jpg ugr_pistol_00785.jpg ugr_pistol_00786.jpg
ugr_pistol_00790.jpg ugr_pistol_00792.jpg ugr_pistol_00794.jpg ugr_pistol_00795.jpg
ugr_pistol_00796.jpg ugr_pistol_00798.jpg ugr_pistol_00799.jpg ugr_pistol_00800.jpg
ugr_pistol_00801.jpg ugr_pistol_00802.jpg ugr_pistol_00803.jpg ugr_pistol_00804.jpg
ugr_pistol_00805.jpg ugr_pistol_00807.jpg ugr_pistol_00808.jpg ugr_pistol_00809.jpg
ugr_pistol_00810.jpg ugr_pistol_00811.jpg ugr_pistol_00812.jpg ugr_pistol_00814.jpg
ugr_pistol_00815.jpg ugr_pistol_00816.jpg ugr_pistol_00817.jpg ugr_pistol_00821.jpg
ugr_pistol_00822.jpg ugr_pistol_00823.jpg ugr_pistol_00824.jpg ugr_pistol_00825.jpg
ugr_pistol_00826.jpg ugr_pistol_00828.jpg ugr_pistol_00829.jpg ugr_pistol_00830.jpg
ugr_pistol_00831.jpg ugr_pistol_00832.jpg ugr_pistol_00833.jpg ugr_pistol_00834.jpg
ugr_pistol_00835.jpg ugr_pistol_00836.jpg ugr_pistol_00837.jpg ugr_pistol_00838.jpg
ugr_pistol_00841.jpg ugr_pistol_00842.jpg ugr_pistol_00843.jpg ugr_pistol_00844.jpg
ugr_pistol_00845.jpg ugr_pistol_00846.jpg ugr_pistol_00848.jpg ugr_pistol_00849.jpg
ugr_pistol_00850.jpg ugr_pistol_00851.jpg ugr_pistol_00852.jpg ugr_pistol_00853.jpg
ugr_pistol_00854.jpg ugr_pistol_00855.jpg ugr_pistol_00856.jpg ugr_pistol_00858.jpg
ugr_pistol_00859.jpg ugr_pistol_00860.jpg ugr_pistol_00862.jpg ugr_pistol_00864.jpg
ugr_pistol_00866.jpg ugr_pistol_00868.jpg ugr_pistol_00869.jpg ugr_pistol_00870.jpg
ugr_pistol_00871.jpg ugr_pistol_00872.jpg ugr_pistol_00873.jpg ugr_pistol_00874.jpg
ugr_pistol_00875.jpg ugr_pistol_00876.jpg ugr_pistol_00877.jpg ugr_pistol_00878.jpg
ugr_pistol_00879.jpg ugr_pistol_00882.jpg ugr_pistol_00884.jpg ugr_pistol_00888.jpg
ugr_pistol_00889.jpg ugr_pistol_00891.jpg ugr_pistol_00892.jpg ugr_pistol_00893.jpg
ugr_pistol_00894.jpg ugr_pistol_00895.jpg ugr_pistol_00896.jpg ugr_pistol_00897.jpg
ugr_pistol_00898.jpg ugr_pistol_00899.jpg ugr_pistol_00900.jpg ugr_pistol_00901.jpg
ugr_pistol_00902.jpg ugr_pistol_00903.jpg ugr_pistol_00904.jpg ugr_pistol_00905.jpg
ugr_pistol_00906.jpg ugr_pistol_00907.jpg ugr_pistol_00908.jpg ugr_pistol_00910.jpg
ugr_pistol_00911.jpg ugr_pistol_00912.jpg ugr_pistol_00913.jpg ugr_pistol_00914.jpg
ugr_pistol_00915.jpg ugr_pistol_00916.jpg ugr_pistol_00917.jpg ugr_pistol_00918.jpg
ugr_pistol_00919.jpg ugr_pistol_00920.jpg ugr_pistol_00922.jpg ugr_pistol_00923.jpg
ugr_pistol_00924.jpg ugr_pistol_00925.jpg ugr_pistol_00926.jpg ugr_pistol_00927.jpg
ugr_pistol_00928.jpg ugr_pistol_00930.jpg ugr_pistol_00931.jpg ugr_pistol_00933.jpg
ugr_pistol_00934.jpg ugr_pistol_00935.jpg ugr_pistol_00937.jpg ugr_pistol_00938.jpg
ugr_pistol_00939.jpg ugr_pistol_00940.jpg ugr_pistol_00942.jpg ugr_pistol_00943.jpg
ugr_pistol_00944.jpg ugr_pistol_00945.jpg ugr_pistol_00946.jpg ugr_pistol_00947.jpg
ugr_pistol_00948.jpg ugr_pistol_00949.jpg ugr_pistol_00950.jpg ugr_pistol_00951.jpg
ugr_pistol_00954.jpg ugr_pistol_00955.jpg ugr_pistol_00956.jpg ugr_pistol_00957.jpg
ugr_pistol_00959.jpg ugr_pistol_00960.jpg ugr_pistol_00962.jpg ugr_pistol_00963.jpg
ugr_pistol_00965.jpg ugr_pistol_00966.jpg ugr_pistol_00967.jpg ugr_pistol_00968.jpg
ugr_pistol_00972.jpg ugr_pistol_00973.jpg ugr_pistol_00975.jpg ugr_pistol_00976.jpg
ugr_pistol_00977.jpg ugr_pistol_00981.jpg ugr_pistol_00984.jpg ugr_pistol_00985.jpg
ugr_pistol_00986.jpg ugr_pistol_00987.jpg ugr_pistol_00988.jpg ugr_pistol_00989.jpg
ugr_pistol_00990.jpg ugr_pistol_00991.jpg ugr_pistol_00992.jpg ugr_pistol_00993.jpg
ugr_pistol_00997.jpg ugr_pistol_00998.jpg ugr_pistol_01000.jpg ugr_pistol_01003.jpg
ugr_pistol_01006.jpg ugr_pistol_01007.jpg ugr_pistol_01008.jpg ugr_pistol_01009.jpg
ugr_pistol_01013.jpg ugr_pistol_01014.jpg ugr_pistol_01015.jpg ugr_pistol_01016.jpg
ugr_pistol_01017.jpg ugr_pistol_01018.jpg ugr_pistol_01019.jpg ugr_pistol_01020.jpg
ugr_pistol_01022.jpg ugr_pistol_01024.jpg ugr_pistol_01025.jpg ugr_pistol_01026.jpg
ugr_pistol_01031.jpg ugr_pistol_01032.jpg ugr_pistol_01033.jpg ugr_pistol_01034.jpg
ugr_pistol_01036.jpg ugr_pistol_01037.jpg ugr_pistol_01040.jpg ugr_pistol_01041.jpg
ugr_pistol_01042.jpg ugr_pistol_01043.jpg ugr_pistol_01044.jpg ugr_pistol_01045.jpg
ugr_pistol_01048.jpg ugr_pistol_01049.jpg ugr_pistol_01050.jpg ugr_pistol_01051.jpg
ugr_pistol_01052.jpg ugr_pistol_01053.jpg ugr_pistol_01055.jpg ugr_pistol_01056.jpg
ugr_pistol_01057.jpg ugr_pistol_01058.jpg ugr_pistol_01059.jpg ugr_pistol_01060.jpg
ugr_pistol_01063.jpg ugr_pistol_01064.jpg ugr_pistol_01065.jpg ugr_pistol_01068.jpg
ugr_pistol_01069.jpg ugr_pistol_01071.jpg ugr_pistol_01072.jpg ugr_pistol_01073.jpg
ugr_pistol_01074.jpg ugr_pistol_01075.jpg ugr_pistol_01076.jpg ugr_pistol_01077.jpg
ugr_pistol_01079.jpg ugr_pistol_01080.jpg ugr_pistol_01081.jpg ugr_pistol_01082.jpg
ugr_pistol_01083.jpg ugr_pistol_01084.jpg ugr_pistol_01085.jpg ugr_pistol_01086.jpg
ugr_pistol_01087.jpg ugr_pistol_01088.jpg ugr_pistol_01090.jpg ugr_pistol_01092.jpg
ugr_pistol_01094.jpg ugr_pistol_01095.jpg ugr_pistol_01096.jpg ugr_pistol_01097.jpg
ugr_pistol_01098.jpg ugr_pistol_01099.jpg ugr_pistol_01100.jpg ugr_pistol_01101.jpg
ugr_pistol_01103.jpg ugr_pistol_01104.jpg ugr_pistol_01105.jpg ugr_pistol_01107.jpg
ugr_pistol_01109.jpg ugr_pistol_01110.jpg ugr_pistol_01111.jpg ugr_pistol_01112.jpg
ugr_pistol_01113.jpg ugr_pistol_01114.jpg ugr_pistol_01115.jpg ugr_pistol_01116.jpg
ugr_pistol_01117.jpg ugr_pistol_01119.jpg ugr_pistol_01120.jpg ugr_pistol_01121.jpg
ugr_pistol_01122.jpg ugr_pistol_01125.jpg ugr_pistol_01126.jpg ugr_pistol_01128.jpg
ugr_pistol_01129.jpg ugr_pistol_01130.jpg ugr_pistol_01131.jpg ugr_pistol_01134.jpg
ugr_pistol_01135.jpg ugr_pistol_01136.jpg ugr_pistol_01137.jpg ugr_pistol_01138.jpg
ugr_pistol_01139.jpg ugr_pistol_01140.jpg ugr_pistol_01142.jpg ugr_pistol_01143.jpg
ugr_pistol_01144.jpg ugr_pistol_01145.jpg ugr_pistol_01147.jpg ugr_pistol_01149.jpg
ugr_pistol_01152.jpg ugr_pistol_01153.jpg ugr_pistol_01154.jpg ugr_pistol_01155.jpg
ugr_pistol_01157.jpg ugr_pistol_01160.jpg ugr_pistol_01161.jpg ugr_pistol_01163.jpg
ugr_pistol_01164.jpg ugr_pistol_01165.jpg ugr_pistol_01168.jpg ugr_pistol_01169.jpg
ugr_pistol_01170.jpg ugr_pistol_01171.jpg ugr_pistol_01172.jpg ugr_pistol_01173.jpg
ugr_pistol_01174.jpg ugr_pistol_01176.jpg ugr_pistol_01177.jpg ugr_pistol_01178.jpg
ugr_pistol_01179.jpg ugr_pistol_01180.jpg ugr_pistol_01181.jpg ugr_pistol_01182.jpg
ugr_pistol_01184.jpg ugr_pistol_01185.jpg ugr_pistol_01186.jpg ugr_pistol_01188.jpg
""".split()
BASE_VAL = """
oi_0244f25e476ff7ba.jpg oi_07b2eeede5b0c02d.jpg oi_0917b43e798cbd64.jpg oi_0970162c4b382ea0.jpg
oi_0b019f09f1189536.jpg oi_11beeac9eb9414af.jpg oi_15b1f000dfae5658.jpg oi_15c01407665866e0.jpg
oi_15c84af90d8f2aba.jpg oi_15fb1be9c6b15a67.jpg oi_18aee0943958c9fc.jpg oi_1d1919da0cd1c638.jpg
oi_1d6c5b47ac435d2d.jpg oi_1e4b8e5f4dacc100.jpg oi_1e94e98adec680bb.jpg oi_1f8044ec515fcf82.jpg
oi_2882a63941f66846.jpg oi_2a6e824fd24b738e.jpg oi_304cc9d32af1afcf.jpg oi_39f7f6bd71435d88.jpg
oi_3a10baa46d3f0c54.jpg oi_3de5b301739f4180.jpg oi_4154dfaba8d55151.jpg oi_46e85892aa8551e5.jpg
oi_475b5ed8e6515e20.jpg oi_4b516fd79ab03702.jpg oi_4c361533bba3cc71.jpg oi_4e3da422de334e62.jpg
oi_57020678eb8b1cfc.jpg oi_5969ac13c797d33a.jpg oi_5abd9b34bf53fae3.jpg oi_5bd15d61f6d6e0f3.jpg
oi_5c9595d1c443aed5.jpg oi_5e0012151b49a3d6.jpg oi_6063f674504d70af.jpg oi_6914cd4f87144738.jpg
oi_6be635847da79224.jpg oi_6f99d8e21650ac0f.jpg oi_71c198cecad6986c.jpg oi_7a69da07c620869f.jpg
oi_815fd57da728a08a.jpg oi_83aa0fb117f71587.jpg oi_893adda2ed6a5357.jpg oi_8b9bce83c09bc24d.jpg
oi_8da2abdf67114aec.jpg oi_8e3eab9ad91b2188.jpg oi_90283fc691871adc.jpg oi_9186d7b4f90ad9de.jpg
oi_9427b04abda62505.jpg oi_946cc8bd4ed79657.jpg oi_9e6d82d0f715abef.jpg oi_a11efa68bbe9b50c.jpg
oi_a2c0b6aa102d4dc8.jpg oi_ae3f559265032474.jpg oi_b4e9c596e2938be7.jpg oi_c13a4fed03a4cea2.jpg
oi_c5c67e4c2eda4372.jpg oi_c7cc6ac3537328d4.jpg oi_c8c9d646eb3e0ae7.jpg oi_cd2ef2f68d5d3baf.jpg
oi_cf1b66cd18d5258f.jpg oi_e46f203af82c8b5a.jpg oi_f561f25cda877473.jpg oi_f5b2872353806ffb.jpg
oi_f6ef3af7b920695d.jpg ugr_knife_01207.jpg ugr_knife_01211.jpg ugr_knife_01217.jpg
ugr_knife_01226.jpg ugr_knife_01242.jpg ugr_knife_01245.jpg ugr_knife_01254.jpg
ugr_knife_01255.jpg ugr_knife_01260.jpg ugr_knife_01268.jpg ugr_knife_01281.jpg
ugr_knife_01303.jpg ugr_knife_01319.jpg ugr_knife_01327.jpg ugr_knife_01337.jpg
ugr_knife_01359.jpg ugr_knife_01386.jpg ugr_knife_01392.jpg ugr_knife_01395.jpg
ugr_knife_01426.jpg ugr_knife_01440.jpg ugr_knife_01443.jpg ugr_knife_01447.jpg
ugr_knife_01458.jpg ugr_knife_01460.jpg ugr_knife_01465.jpg ugr_knife_01469.jpg
ugr_knife_01471.jpg ugr_knife_01476.jpg ugr_knife_01494.jpg ugr_knife_01507.jpg
ugr_knife_01560.jpg ugr_knife_01581.jpg ugr_knife_01586.jpg ugr_knife_01601.jpg
ugr_knife_01602.jpg ugr_knife_01611.jpg ugr_knife_01634.jpg ugr_knife_01655.jpg
ugr_knife_01668.jpg ugr_knife_01680.jpg ugr_knife_01691.jpg ugr_knife_01695.jpg
ugr_knife_01699.jpg ugr_knife_01703.jpg ugr_knife_01718.jpg ugr_knife_01737.jpg
ugr_knife_01745.jpg ugr_knife_01752.jpg ugr_knife_01770.jpg ugr_knife_01801.jpg
ugr_knife_01833.jpg ugr_knife_01840.jpg ugr_knife_01841.jpg ugr_knife_01849.jpg
ugr_knife_01854.jpg ugr_knife_01872.jpg ugr_knife_01886.jpg ugr_knife_01902.jpg
ugr_knife_01917.jpg ugr_knife_01920.jpg ugr_knife_01926.jpg ugr_knife_01962.jpg
ugr_knife_01981.jpg ugr_knife_01984.jpg ugr_knife_01999.jpg ugr_knife_02003.jpg
ugr_knife_02018.jpg ugr_knife_02029.jpg ugr_knife_02041.jpg ugr_knife_02048.jpg
ugr_knife_02049.jpg ugr_knife_02068.jpg ugr_knife_02072.jpg ugr_knife_02089.jpg
ugr_knife_02095.jpg ugr_knife_02097.jpg ugr_knife_02123.jpg ugr_knife_02124.jpg
ugr_knife_02141.jpg ugr_knife_02144.jpg ugr_pistol_00010.jpg ugr_pistol_00023.jpg
ugr_pistol_00027.jpg ugr_pistol_00045.jpg ugr_pistol_00088.jpg ugr_pistol_00093.jpg
ugr_pistol_00108.jpg ugr_pistol_00116.jpg ugr_pistol_00121.jpg ugr_pistol_00127.jpg
ugr_pistol_00145.jpg ugr_pistol_00157.jpg ugr_pistol_00170.jpg ugr_pistol_00173.jpg
ugr_pistol_00179.jpg ugr_pistol_00184.jpg ugr_pistol_00194.jpg ugr_pistol_00206.jpg
ugr_pistol_00227.jpg ugr_pistol_00232.jpg ugr_pistol_00236.jpg ugr_pistol_00248.jpg
ugr_pistol_00254.jpg ugr_pistol_00255.jpg ugr_pistol_00260.jpg ugr_pistol_00272.jpg
ugr_pistol_00278.jpg ugr_pistol_00282.jpg ugr_pistol_00315.jpg ugr_pistol_00332.jpg
ugr_pistol_00334.jpg ugr_pistol_00336.jpg ugr_pistol_00337.jpg ugr_pistol_00355.jpg
ugr_pistol_00359.jpg ugr_pistol_00363.jpg ugr_pistol_00364.jpg ugr_pistol_00390.jpg
ugr_pistol_00404.jpg ugr_pistol_00423.jpg ugr_pistol_00427.jpg ugr_pistol_00445.jpg
ugr_pistol_00454.jpg ugr_pistol_00457.jpg ugr_pistol_00458.jpg ugr_pistol_00461.jpg
ugr_pistol_00476.jpg ugr_pistol_00521.jpg ugr_pistol_00522.jpg ugr_pistol_00523.jpg
ugr_pistol_00524.jpg ugr_pistol_00529.jpg ugr_pistol_00534.jpg ugr_pistol_00539.jpg
ugr_pistol_00563.jpg ugr_pistol_00566.jpg ugr_pistol_00573.jpg ugr_pistol_00605.jpg
ugr_pistol_00633.jpg ugr_pistol_00639.jpg ugr_pistol_00647.jpg ugr_pistol_00666.jpg
ugr_pistol_00682.jpg ugr_pistol_00684.jpg ugr_pistol_00702.jpg ugr_pistol_00708.jpg
ugr_pistol_00709.jpg ugr_pistol_00710.jpg ugr_pistol_00723.jpg ugr_pistol_00726.jpg
ugr_pistol_00771.jpg ugr_pistol_00789.jpg ugr_pistol_00797.jpg ugr_pistol_00857.jpg
ugr_pistol_00861.jpg ugr_pistol_00867.jpg ugr_pistol_00883.jpg ugr_pistol_00909.jpg
ugr_pistol_00941.jpg ugr_pistol_00958.jpg ugr_pistol_00961.jpg ugr_pistol_00974.jpg
ugr_pistol_00979.jpg ugr_pistol_00996.jpg ugr_pistol_01005.jpg ugr_pistol_01010.jpg
ugr_pistol_01021.jpg ugr_pistol_01030.jpg ugr_pistol_01078.jpg ugr_pistol_01089.jpg
ugr_pistol_01106.jpg ugr_pistol_01124.jpg ugr_pistol_01148.jpg ugr_pistol_01166.jpg
""".split()
SYNTHETIC_150 = """
000003.jpg 000042.jpg 000055.jpg 000095.jpg
000121.jpg 000123.jpg 000127.jpg 000132.jpg
000154.jpg 000155.jpg 000237.jpg 000250.jpg
000286.jpg 000319.jpg 000370.jpg 000373.jpg
000387.jpg 000415.jpg 000424.jpg 000435.jpg
000477.jpg 000479.jpg 000504.jpg 000509.jpg
000548.jpg 000560.jpg 000561.jpg 000584.jpg
000614.jpg 000641.jpg 000642.jpg 000668.jpg
000680.jpg 000712.jpg 000773.jpg 000801.jpg
000827.jpg 000868.jpg 000870.jpg 000876.jpg
000902.jpg 000922.jpg 000950.jpg 000956.jpg
000968.jpg 000994.jpg 000997.jpg 000998.jpg
001011.jpg 001047.jpg 001068.jpg 001075.jpg
001089.jpg 001093.jpg 001101.jpg 001112.jpg
001131.jpg 001165.jpg 001177.jpg 001179.jpg
001186.jpg 001226.jpg 001292.jpg 001293.jpg
001302.jpg 001341.jpg 001374.jpg 001377.jpg
001378.jpg 001384.jpg 001403.jpg 001406.jpg
001437.jpg 001443.jpg 001448.jpg 001454.jpg
001460.jpg 001475.jpg 001511.jpg 001529.jpg
001541.jpg 001551.jpg 001570.jpg 001665.jpg
001677.jpg 001683.jpg 001713.jpg 001721.jpg
001772.jpg 001778.jpg 001802.jpg 001820.jpg
001822.jpg 001827.jpg 001895.jpg 001932.jpg
001965.jpg 002043.jpg 002057.jpg 002060.jpg
002069.jpg 002070.jpg 002078.jpg 002101.jpg
002109.jpg 002114.jpg 002133.jpg 002149.jpg
002179.jpg 002211.jpg 002217.jpg 002236.jpg
002241.jpg 002250.jpg 002265.jpg 002277.jpg
002290.jpg 002297.jpg 002305.jpg 002311.jpg
002312.jpg 002324.jpg 002334.jpg 002363.jpg
002369.jpg 002431.jpg 002445.jpg 002459.jpg
002502.jpg 002507.jpg 002600.jpg 002649.jpg
002663.jpg 002670.jpg 002679.jpg 002690.jpg
002701.jpg 002729.jpg 002754.jpg 002763.jpg
002809.jpg 002853.jpg 002856.jpg 002857.jpg
002871.jpg 002908.jpg 002919.jpg 002935.jpg
002962.jpg 002988.jpg
""".split()
MANUAL_150 = """
cold_weapon_end_020.jpg cold_weapon_end_021.jpg cold_weapon_end_022.jpg cold_weapon_side_001.jpg
cold_weapon_side_002.jpg cold_weapon_side_003.jpg cold_weapon_top_001.jpg cold_weapon_top_002.jpg
cold_weapon_top_003.jpg cold_weapon_top_004.jpg cold_weapon_top_005.jpg cold_weapon_top_006.jpg
cold_weapon_top_007.jpg cold_weapon_top_008.jpg cold_weapon_top_009.jpg cold_weapon_top_010.jpg
cold_weapon_top_011.jpg cold_weapon_top_012.jpg cold_weapon_top_013.jpg cold_weapon_top_014.jpg
cold_weapon_top_015.jpg cold_weapon_top_016.jpg cold_weapon_top_017.jpg cold_weapon_top_018.jpg
cold_weapon_top_019.jpg cold_weapon_top_020.jpg cold_weapon_top_021.jpg cold_weapon_top_022.jpg
cold_weapon_top_023.jpg cold_weapon_top_024.jpg cold_weapon_top_025.jpg cold_weapon_top_026.jpg
cold_weapon_top_027.jpg cold_weapon_top_028.jpg cold_weapon_top_029.jpg cold_weapon_top_030.jpg
cold_weapon_top_031.jpg cold_weapon_top_032.jpg cold_weapon_top_033.jpg cold_weapon_top_034.jpg
cold_weapon_top_035.jpg cold_weapon_top_036.jpg cold_weapon_top_037.jpg cold_weapon_top_038.jpg
cold_weapon_top_039.jpg cold_weapon_top_040.jpg cold_weapon_top_041.jpg cold_weapon_top_042.jpg
cold_weapon_top_043.jpg cold_weapon_top_044.jpg cold_weapon_top_045.jpg cold_weapon_top_046.jpg
cold_weapon_top_047.jpg cold_weapon_top_048.jpg cold_weapon_top_049.jpg cold_weapon_top_050.jpg
cold_weapon_top_051.jpg cold_weapon_top_052.jpg cold_weapon_top_053.jpg cold_weapon_top_054.jpg
cold_weapon_top_055.jpg cold_weapon_top_056.jpg cold_weapon_top_057.jpg cold_weapon_top_058.jpg
cold_weapon_top_059.jpg cold_weapon_top_060.jpg cold_weapon_top_061.jpg cold_weapon_top_062.jpg
cold_weapon_top_063.jpg cold_weapon_top_064.jpg cold_weapon_top_065.jpg cold_weapon_top_066.jpg
cold_weapon_top_067.jpg cold_weapon_top_068.jpg cold_weapon_top_069.jpg firearm_end_001.jpg
firearm_end_002.jpg firearm_end_003.jpg firearm_end_004.jpg firearm_end_005.jpg
firearm_end_006.jpg firearm_end_007.jpg firearm_side_001.jpg firearm_side_002.jpg
firearm_side_003.jpg firearm_side_004.jpg firearm_side_005.jpg firearm_side_006.jpg
firearm_side_007.jpg firearm_side_008.jpg firearm_side_009.jpg firearm_side_010.jpg
firearm_side_011.jpg firearm_side_012.jpg firearm_side_013.jpg firearm_side_014.jpg
firearm_side_015.jpg firearm_side_016.jpg firearm_side_017.jpg firearm_side_018.jpg
firearm_side_019.jpg firearm_side_020.jpg firearm_top_001.jpg firearm_top_002.jpg
firearm_top_003.jpg firearm_top_004.jpg firearm_top_005.jpg firearm_top_006.jpg
firearm_top_007.jpg firearm_top_008.jpg firearm_top_009.jpg firearm_top_010.jpg
firearm_top_011.jpg firearm_top_012.png firearm_top_013.jpg firearm_top_014.jpg
firearm_top_015.jpg firearm_top_016.jpg firearm_top_017.jpg firearm_top_018.jpg
firearm_top_019.jpg firearm_top_020.jpg firearm_top_021.jpg firearm_top_023.jpg
firearm_top_024.jpg firearm_top_025.jpg firearm_top_026.jpg firearm_top_027.jpg
firearm_top_028.jpg firearm_top_029.jpg firearm_top_030.jpg firearm_top_031.jpg
firearm_top_032.jpg firearm_top_033.jpg firearm_top_034.jpg firearm_top_035.jpg
firearm_top_036.jpg firearm_top_037.jpg firearm_top_038.jpg firearm_top_039.jpg
firearm_top_040.jpg firearm_top_041.jpg firearm_top_042.jpg firearm_top_043.jpg
firearm_top_044.jpg firearm_top_045.jpg firearm_top_046.jpg firearm_top_047.jpg
firearm_top_048.jpg firearm_top_049.jpg
""".split()


if __name__ == "__main__":
    main()
