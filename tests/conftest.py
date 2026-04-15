import os
import pytest
from PIL import Image

@pytest.fixture(scope="session", autouse=True)
def create_dummy_raw_data():
    base = 'data/raw'
    for m in ['iris_left', 'iris_right']:
        os.makedirs(f'{base}/{m}', exist_ok=True)
        img = Image.new('L', (100, 100), color=128)
        for stem in ['0', '1', '2', '3', '4', 'abc', '001', '002', 'il']:
            img.save(f'{base}/{m}/{stem}.bmp')
    os.makedirs(f'{base}/fingerprint', exist_ok=True)
    img_rgb = Image.new('RGB', (100, 100), color=(128,128,128))
    for stem in ['0', '1', '2', '3', '4', 'abc', '001', '002', 'f']:
        img_rgb.save(f'{base}/fingerprint/{stem}.bmp')

