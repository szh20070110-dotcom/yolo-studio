# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

datas = [('yolo_icon.ico', '.')]
datas += collect_data_files('ultralytics')
datas += copy_metadata('ultralytics')
datas += copy_metadata('lap')
hiddenimports = collect_submodules('ultralytics')
hiddenimports += collect_submodules('mss')
hiddenimports += collect_submodules('dxcam')
hiddenimports += collect_submodules('lap')
hiddenimports += ['thop', 'yaml', 'PIL._tkinter_finder']

excludes = [
    'IPython', 'jupyter', 'notebook', 'pytest', 'sphinx', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6',
    'matplotlib.tests', 'numpy.tests', 'pandas.tests', 'scipy.tests',
    'torch.utils.tensorboard', 'torchvision.datasets',
]

a = Analysis(
    ['yolo_studio.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='YOLO实时识别',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['yolo_icon.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='YOLO实时识别',
)
