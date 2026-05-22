from sonar_rendering.didson.pyDIDSON import DIDSON


def get_frames_from_aris(source_fp: str, start_frame: int = 0, end_frame: int = -1):
    didson = DIDSON(file=source_fp)
    frames, unwarped_frames = didson.load_frames(
        start_frame=start_frame, end_frame=end_frame, return_unwarped=True
    )
    return frames, unwarped_frames
