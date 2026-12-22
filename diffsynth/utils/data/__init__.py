import imageio
import numpy as np
from tqdm import tqdm


def save_video(frames, save_path, fps, quality=9, ffmpeg_params=None):
    writer = imageio.get_writer(
        save_path,
        fps=fps,
        quality=quality,
        ffmpeg_params=ffmpeg_params,
    )
    for frame in tqdm(frames, desc="Saving video"):
        writer.append_data(np.array(frame))
    writer.close()
