"""Install CloudSeg dependencies into the Python interpreter running this file."""

import subprocess
import sys
from pathlib import Path


def main():
    if sys.version_info[:2] not in ((3, 10), (3, 11)) or sys.maxsize <= 2**32:
        raise SystemExit('在 IDE 中选择 64 位 Python 3.10 或 3.11 虚拟环境后重新运行。')

    requirements = Path(__file__).resolve().with_name('requirements.txt')
    pip = [sys.executable, '-m', 'pip', 'install']
    subprocess.run(
        [*pip, 'torch==2.1.0+cu121', 'torchvision==0.16.0+cu121',
         '--index-url', 'https://download.pytorch.org/whl/cu121'],
        check=True,
    )
    subprocess.run([*pip, '-r', str(requirements)], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
    print('依赖安装完成。可以在 IDE 中运行 scripts/smoke_test.py 进行自检。')


if __name__ == '__main__':
    main()
