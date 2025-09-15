# debug_run.py
import os, sys, json
print("cwd:", os.getcwd())
print("python sys.path[0]:", sys.path[0])
print("files in cwd:", os.listdir('.'))
print("config.DATA_DIR check:")
from config import DATA_DIR
print("DATA_DIR:", DATA_DIR)
print("exists:", os.path.exists(DATA_DIR))
if os.path.exists(DATA_DIR):
    print("subfolders:", [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR,d))])
