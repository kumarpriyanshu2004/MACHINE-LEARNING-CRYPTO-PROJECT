"""download_data.py
Downloads dataset from Google Drive (if needed). If gdown is unavailable or the file is already present,
it will not re-download. Place your Google Drive shareable URL in the DRIVE_URL variable.
"""
import os
import argparse
def main(data_dir, drive_url):
    os.makedirs(data_dir, exist_ok=True)
    target = os.path.join(data_dir, "crypto.csv")
    if os.path.exists(target):
        print(f"Data already exists at {target}")
        return
    try:
        import gdown
        print("Downloading dataset via gdown...")
        gdown.download(drive_url, target, quiet=False)
        print("Downloaded to", target)
    except Exception as e:
        print("Could not download automatically. Error:", e)
        print("Please download the data manually from the drive link and put it into", target)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data', help='Directory to save dataset')
    parser.add_argument('--drive_url', default='https://drive.google.com/drive/folders/10BRgPip2Zj_56is3DilJCowjfyT6E9AM', help='Google Drive folder or file url')
    args = parser.parse_args()
    main(args.data_dir, args.drive_url)
