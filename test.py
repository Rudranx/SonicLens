import os

audio_dir = "dataset/audio"
image_dir = "dataset/images"

# Get base names (without extensions)
audio_files = set([os.path.splitext(f)[0] for f in os.listdir(audio_dir) if f.endswith(".mp3")])
image_files = set([os.path.splitext(f)[0] for f in os.listdir(image_dir)])

# Find missing images
missing_images = audio_files - image_files

print("Missing images for these songs:")
for song in missing_images:
    print(song)

print("\nTotal missing:", len(missing_images))