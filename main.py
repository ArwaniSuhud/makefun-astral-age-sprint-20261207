import os, shutil
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'keyframes.jpg')
out = os.path.join(os.environ.get('MAKEFUN_OUTPUT_DIR', '/output'), 'entry.png')
os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
shutil.copyfile(src, out)
print(out)
