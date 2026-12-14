"""离线迁移。源实验和恢复目标永不共用数据库目录。"""

import os
import shutil
import tarfile
import tempfile
from pathlib import Path

from ..database import open_database
from ..experiment import experiment_root, locked_experiment, read_config, sync_directory
from ..maintenance import verify_experiment
from .bundle import sha256, unpack, write_bundle

PROJECT = Path(__file__).resolve().parents[2]


def _source(destination: Path) -> None:
    # 构建只依赖仓库源码和镜像里的库，不需要 MiniZero、宿主 build/ 或任何其他实验。
    with tarfile.open(destination / "source.tar", "w") as archive:
        for name in ("CMakeLists.txt", "launch.py", "launch_test.py", "compose.yaml", "LICENSE", "README.md"):
            archive.add(PROJECT / name, name, recursive=False)
        for folder in ("src", "tests", "xiaqi", "docker", "docs"):
            for path in sorted((PROJECT / folder).rglob("*")):
                relative = path.relative_to(PROJECT)
                if (not path.is_file() or path.resolve() != path or path.suffix in {".pyc", ".pyo"}
                        or any(p.startswith(".") or p == "__pycache__" for p in relative.parts)):
                    continue
                archive.add(path, relative.as_posix(), recursive=False)


async def pack(name: str, output: Path | None = None) -> Path:
    """取得源实验写锁，核验最新档和数据库后生成上传目录。重复打包使用带编号的新目录。"""
    parent = output or PROJECT / "dist"
    parent.mkdir(parents=True, exist_ok=True)
    with locked_experiment(name) as exp, tempfile.TemporaryDirectory(dir=parent, prefix=".packing-") as tmp:
        cfg = read_config(exp.root, new=False)
        folder = Path(tmp) / "upload"
        folder.mkdir()
        with open_database(exp) as store:
            info = await verify_experiment(exp, cfg, store)
            seed = write_bundle(exp.root, info, store.dumper(), destination=folder)
        _source(folder)
        shutil.copyfile(PROJECT / "xiaqi/cloud/start.sh", folder / "start.sh")
        shutil.copyfile(PROJECT / "xiaqi/cloud/README.md", folder / "README.md")
        shutil.copyfile(exp.root / "experiment.json", folder / "experiment.json")
        (folder / "experiment").write_text(name + "\n", encoding="utf8")
        checks = {p.name: sha256(p) for p in folder.iterdir() if p != seed}
        checks[seed.name] = seed.stem.rsplit("-", 1)[1]
        (folder / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in checks.items()), encoding="ascii")
        target = parent / name
        n = 1
        while target.exists() or target.is_symlink():
            n += 1
            target = parent / f"{name}-{n}"
        os.rename(folder, target)
        sync_directory(parent)
        print(f"上传整个目录 {target}，Step {info.model_step}，{sum(p.stat().st_size for p in target.iterdir())} B")
        return target


async def restore(name: str, source: Path) -> Path:
    """从可信 tar 恢复到新实验。隔离目录内完成 PG 恢复和引擎核验，成功后整体改名，拒绝覆盖。"""
    target = experiment_root(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"恢复目标已存在 {target}")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".restore-") as tmp:
        stage = Path(tmp)
        stage.chmod(0o755)  # root 容器中仅 postgres 用户启动数据库，需可穿过暂存目录。
        with locked_experiment(name, new=True, runs=stage) as exp:
            dump = unpack(source, exp.root)
            cfg = read_config(exp.root, new=False)
            with open_database(exp, restore=dump) as store:
                info = await verify_experiment(exp, cfg, store)
            dump.unlink()
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"恢复目标已存在 {target}")
            os.rename(exp.root, target)
            sync_directory(target.parent)
    print(f"已核验并恢复 {target}，Step {info.model_step}，版本 {info.model_version}")
    return target
