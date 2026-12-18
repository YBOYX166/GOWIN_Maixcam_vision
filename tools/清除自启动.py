import os

path = "/maixapp/auto_start.txt"

if os.path.exists(path):
    os.remove(path)

print("Autostart disabled")