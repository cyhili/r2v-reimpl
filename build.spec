# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置 - 可视化框选矢量化工具

使用 --onedir 模式（目录打包），避免 --onefile 模式的临时目录
提取/清理问题（"Failed to remove temporary directory" 警告）。
产出: dist/R2V可视化矢量化/R2V可视化矢量化.exe
"""

block_cipher = None

a = Analysis(
    ['visual_roi_select.py'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[
        'tkinter',
        'tkinter.ttk',
        'tkinter.filedialog',
        'tkinter.messagebox',
        'PIL.Image',
        'PIL.ImageTk',
        'cv2',
        'cv2.ximgproc',
        'numpy',
        'tkinterdnd2',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'matplotlib',
        'scipy',
        'pandas',
        'pytest',
        'PyPDF2',
        'IPython',
        'jupyter',
        'notebook',
        'sphinx',
        'docutils',
        'windnd',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='R2V可视化矢量化',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    console=False,
    disable_windowed_traceback=True,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='R2V可视化矢量化',
)