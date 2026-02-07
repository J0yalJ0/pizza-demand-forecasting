import subprocess
import sys

commands = [
    ["-m", "src.data.generate_data"],
    ["-m", "src.features.build_features"],
    ["-m", "src.models.train_rf"],
    ["-m", "src.models.train_xgb"],
    ["-m", "src.models.predict"]
]

for cmd in commands:
    subprocess.run([sys.executable] + cmd, check=True)
