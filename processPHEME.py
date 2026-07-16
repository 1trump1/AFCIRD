import os
import json
import glob
import pandas as pd
from tqdm import tqdm
from datetime import datetime


DATASET_ROOT = "your file"
TEXT_DATA_DIR = "your file"  #
IMAGE_DATA_DIR = "your file"  #
CONTENT_CSV_PATH = "your file"
OUTPUT_FILE = "your file"


LABEL_FOLDER_MAP = {
    0: "non_rumor",
    1: "rumor"
}


def parse_twitter_date(date_str):

    try:
        ts = datetime.strptime(date_str, '%a %b %d %H:%M:%S %z %Y').timestamp()
        return int(ts)
    except:
        return 0


def process_pheme_dataset():

    print(f"Reading Files: {CONTENT_CSV_PATH} ...")
    try:
        df = pd.read_csv(CONTENT_CSV_PATH)
    except Exception as e:
        print(f"Error {CONTENT_CSV_PATH}。Ensure file exsiting。\n{e}")
        return


    df['mid'] = df['mid'].astype(str)

    all_samples = []
    missing_folders = 0
    missing_images = 0

    print(f"Strating process {len(df)} records...")

    
    for index, row in tqdm(df.iterrows(), total=len(df)):
        mid = row['mid']
        img_num = row['imgnum']
        label = row['label']


        category_folder = LABEL_FOLDER_MAP.get(label, "rumor")

        event_path = os.path.join(TEXT_DATA_DIR, category_folder, mid)


        if not os.path.exists(event_path):
            other_category = "rumor" if category_folder == "non_romor" else "non_romor"
            event_path_retry = os.path.join(TEXT_DATA_DIR, other_category, mid)
            if os.path.exists(event_path_retry):
                event_path = event_path_retry
            else:

                missing_folders += 1
                continue


        image_filename = f"{img_num}.jpg"
        image_path = os.path.join(IMAGE_DATA_DIR, image_filename)


        if not os.path.exists(image_path):

            image_path_jpg = os.path.join(IMAGE_DATA_DIR, f"{img_num}.jpg")
            if os.path.exists(image_path_jpg):
                image_path = image_path_jpg
            else:
                # print(f"Skip: Image not found {image_filename}")
                missing_images += 1
                continue


        source_tweet_dir = os.path.join(event_path, "source-tweet")
        source_files = glob.glob(os.path.join(source_tweet_dir, "*.json"))

        if not source_files:
            continue

        with open(source_files[0], 'r', encoding='utf-8') as f:
            source_data = json.load(f)

        source_text = source_data.get('text', '')
        source_user_id = str(source_data['user']['id'])
        source_time = parse_twitter_date(source_data['created_at'])


        reactions_dir = os.path.join(event_path, "reactions")
        comments_list = []
        propagation_edges = []


        if os.path.exists(reactions_dir):
            reaction_files = glob.glob(os.path.join(reactions_dir, "*.json"))

            for r_file in reaction_files:
                try:
                    with open(r_file, 'r', encoding='utf-8') as f:
                        r_data = json.load(f)


                    if 'text' in r_data:
                        comments_list.append(r_data['text'])


                    r_user_id = str(r_data['user']['id'])
                    r_time = parse_twitter_date(r_data['created_at'])
                    parent_id = str(r_data.get('in_reply_to_user_id', source_user_id))

                    if parent_id == 'None' or parent_id == 'null':
                        parent_id = source_user_id

                    propagation_edges.append([parent_id, r_user_id, r_time])
                except:
                    continue


        sample = {
            "post_id": mid,
            "label": int(label),
            "content": source_text,
            "image_path": image_path,
            "img_num": int(img_num),
            "comments": comments_list,
            "propagation_graph": propagation_edges,
            "root_user_id": source_user_id
        }

        all_samples.append(sample)


    print(f"\nSuccess！")
    print(f"CSV : {len(df)}")
    print(f"Missing_folders: {missing_folders}")
    print(f"Missing_images: {missing_images}")
    print(f"Final: {len(all_samples)}")

    if len(all_samples) > 0:
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(all_samples, f, indent=4, ensure_ascii=False)
        print(f"Output file is: {OUTPUT_FILE}")
    else:
        print("Warning!")


if __name__ == "__main__":
    process_pheme_dataset()