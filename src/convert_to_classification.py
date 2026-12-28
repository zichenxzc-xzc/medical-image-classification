# convert YOLO detection dataset (VinDr-CXR) into a folder-per-class dataset for classification
# each image is labeled by the FIRST finding in its YOLO label file; images with no findings -> 'normal'
import os   #interact with os (file paths, checking if file exist, listing directories)
import shutil   #provide high-level file operations (copy files, move files)

DATA_DIR = 'path/to/vinDr_yolo_640'
OUTPUT_DIR = 'path/to/classification_data'
SPLITS = {'train': 'train', 'val_split': 'val'} 

# folder names used in training (class0 = Aortic enlargement...) 
CLASS_NAMES = [f'class{i}' for i in range(14)]
 
def get_class(label_path):  #extract class ID from a YOLO label file
    if not os.path.exists(label_path):  #if label file does not exist for this image
        return -1   #treat as "normal"
    with open(label_path) as f:    #open label file and read all lines into a list
        lines = f.readlines()
    if not lines:   #check if file is empty
        return -1
    return int(lines[0].split()[0]) #lines[0]: first line of label file; .split(): split into parts; 
                                    #[0]: take first element; int(): convert to int as class ID
                                # YOLO label format reminder: each line is class_id x_center y_center width height

for src_split, out_split in SPLITS.items():
    image_dir = os.path.join(DATA_DIR, 'images', src_split)
    label_dir = os.path.join(DATA_DIR, 'labels', src_split)
    count = 0
    for img in os.listdir(image_dir):
        if not img.endswith(('.jpg', '.png', '.jpeg')):
            continue
        name = os.path.splitext(img)[0] #extract filename without extension: image001.png --> image001
        label_path = os.path.join(label_dir, name + '.txt') #construct full path to corresponding label file
        cls = get_class(label_path) #call get_class()
  
        if cls == -1:
            dest = os.path.join(OUTPUT_DIR, out_split, 'normal')  #'test' OR 'val'
        else:
            dest = os.path.join(OUTPUT_DIR, out_split, CLASS_NAMES[cls])  #'test' OR 'val'
        #destination = .../classification_data/train/class2/
        if not os.path.exists(dest):    #check if destination folder exists; if not, create it
            os.makedirs(dest)
     
        shutil.copy(os.path.join(image_dir, img), dest) #copy image file from source to destination
        count += 1
        if count % 100 == 0:    #print progress every 100 images
            print(f"[{out_split}] processed {count} images")

    print(f"[{out_split}] done: {count} images")