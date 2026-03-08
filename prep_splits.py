import os
from sklearn.model_selection import train_test_split
import pandas as pd
import librosa

def random_split_and_prep_ljspeech_metadata(
    path_to_data,
    path_to_save="data/",
    seed=42,
    val_split_pct=0.1,
    test_split_pct=0.1,
    sort=True,
):

    total_eval_split = val_split_pct + test_split_pct
    if not (0 < val_split_pct < 1 and 0 < test_split_pct < 1):
        raise ValueError("val_split_pct and test_split_pct must both be in (0, 1).")
    if total_eval_split >= 1:
        raise ValueError("val_split_pct + test_split_pct must be < 1.")

    path_to_metadata = os.path.join(path_to_data, "metadata.csv")
    
    metadata = pd.read_csv(path_to_metadata, sep="|", header=None)
    metadata.columns = ["file_path", "raw_transcript", "normalized_transcript"]

    # Normalized Transcription: transcription with numbers, ordinals, and monetary units expanded into full words (UTF-8).
    #e.g 98---> ninety eight
    metadata = metadata[["file_path", "normalized_transcript"]]

    ### Couple of rows with nan for normalized transcripts, remove them ###
    metadata = metadata[~metadata['normalized_transcript'].isna()].reset_index(drop=True)
    
    ### Get Full Path to Audios ###
    full_path_func = lambda x: os.path.join(path_to_data, "wavs", f"{x}.wav")
    metadata["file_path"] = metadata["file_path"].apply(full_path_func)

    ### Verify Paths ###
    verify_func = lambda x: os.path.isfile(x)
    exists = metadata["file_path"].apply(verify_func)
    assert all(list(exists)), "Check path_to_data or files, something is missing"

    ### Get Durations ###
    duration_func = lambda x: librosa.get_duration(path=x)
    metadata["duration"] = metadata["file_path"].apply(duration_func)

    ### Random Split: train and remaining ###
    train_df, remaining_df = train_test_split(
        metadata,
        test_size=total_eval_split,
        random_state=seed
    )

    ### Split remaining into val and test ###
    val_ratio_in_remaining = val_split_pct / total_eval_split
    val_df, test_df = train_test_split(
        remaining_df,
        test_size=(1 - val_ratio_in_remaining),
        random_state=seed
    )

    ### Sort From Longest to Shortest (so Padding is minimized) ###
    if sort:
        train_df = train_df.sort_values(by=["duration"], ascending=False)
        val_df = val_df.sort_values(by=["duration"], ascending=False)
        test_df = test_df.sort_values(by=["duration"], ascending=False)

    train_df.to_csv(os.path.join(path_to_save, "train_metadata.csv"), index=False)
    val_df.to_csv(os.path.join(path_to_save, "val_metadata.csv"), index=False)
    test_df.to_csv(os.path.join(path_to_save, "test_metadata.csv"), index=False)

    print("Done")

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--path_to_ljspeech", type=str, required=True)
    parser.add_argument("--path_to_save", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_split_pct", type=float, default=0.1)
    parser.add_argument("--test_split_pct", type=float, default=0.1)

    args = parser.parse_args()

    random_split_and_prep_ljspeech_metadata(args.path_to_ljspeech, 
                                            args.path_to_save,
                                            args.seed,
                                            args.val_split_pct,
                                            args.test_split_pct)
