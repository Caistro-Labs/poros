"""Fixed source recordings, rational frame selections and bounded parallel download."""

from concurrent.futures import ThreadPoolExecutor

from ycb_archive import fetch, index

SPLITS = {"train": (1, 4, 7, 50), "val": (59,), "test": (70, 82)}
LENGTHS = {1: 1111, 4: 2171, 7: 2017, 50: 1916, 59: 1863, 70: 1015, 82: 742}
STILL_PERCENT = (10, 23, 30, 40, 51, 65, 72, 86, 90)
CLIP_FRAMES = 49


def stills(scene):
    return [LENGTHS[scene] * percent // 100 + 1 for percent in STILL_PERCENT]


def start(scene):
    return LENGTHS[scene] * 30 // 100 + 1


def download(workers):
    jobs = []
    for scene in LENGTHS:
        entries = index(scene)
        clip = range(start(scene), start(scene) + CLIP_FRAMES)
        label_frames = set(stills(scene)) | set(clip[::8])
        for frame in sorted(set(clip) | label_frames):
            jobs.append((scene, entries, f"{frame:06d}-color.png"))
            if frame in label_frames:
                jobs.append((scene, entries, f"{frame:06d}-label.png"))
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(fetch, *job) for job in jobs]
        for future in futures:
            future.result()
