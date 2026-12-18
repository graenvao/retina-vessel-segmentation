"""Upload validation shared by the Streamlit app and tests."""
from PIL import Image
MAX_BYTES=15*1024*1024; MAX_PIXELS=16_000_000; MIN_SIDE=128; MAX_SIDE=4096
def validate_upload(size_bytes:int, image:Image.Image)->None:
    if size_bytes<=0 or size_bytes>MAX_BYTES: raise ValueError("File must be between 1 byte and 15 MB.")
    if image.format not in {"TIFF","PNG"}: raise ValueError("Choose a TIFF (.tif) or PNG image.")
    w,h=image.size
    if min(w,h)<MIN_SIDE or max(w,h)>MAX_SIDE or w*h>MAX_PIXELS:
        raise ValueError("Image dimensions must be 128-4096 px per side and at most 16 megapixels.")
    if not 0.5 <= w/h <= 2.0: raise ValueError("Image aspect ratio must be between 0.5 and 2.0 (fundus-like).")
