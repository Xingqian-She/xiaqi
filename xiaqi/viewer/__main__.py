"""python -m xiaqi.viewer NAME [--host HOST] [--port PORT]。"""

import argparse

import uvicorn

from ..experiment.files import experiment_root
from .server import create_app


def main() -> None:
    """独立提供一个实验的复盘页面，默认只监听本机，Ctrl+C 只停止查看服务。"""
    parser = argparse.ArgumentParser(description="查看已完成的自对弈和认输试算")
    parser.add_argument("name", metavar="NAME")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    app = create_app(experiment_root(args.name))
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
