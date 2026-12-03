"""All mutable research artifacts belong to an explicit external workspace."""
from pathlib import Path
import os

def workspace():
    return Path(os.environ.get('VRFB_WORKSPACE', Path.cwd() / 'workspace')).resolve()

def configure(path):
    root=Path(path).resolve()
    package=Path(__file__).resolve().parent
    if root==package or package.is_relative_to(root) or root.is_relative_to(package):
        raise ValueError('Choose an output workspace separate from the installed source tree.')
    root.mkdir(parents=True,exist_ok=True)
    for name in ['configs','configs/initial_states','data/processed']:
        (root/name).mkdir(parents=True,exist_ok=True)
    os.environ['VRFB_WORKSPACE']=str(root)
    return root
