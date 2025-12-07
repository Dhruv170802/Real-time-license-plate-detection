import os
import re
import cv2
import easyocr
import xml.etree.ElementTree as ET
import csv
from difflib import SequenceMatcher


images_dir = 'images'          
annotations_dir = 'annotations'
plates_dir = 'plates'          
vis_dir = 'visualized'         
ground_truth_csv = 'image.csv' 

os.makedirs(plates_dir, exist_ok=True)
os.makedirs(vis_dir, exist_ok=True)


reader = easyocr.Reader(['en'])   

ALLOWED = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ.-'

ground_truth = {}
if os.path.exists(ground_truth_csv):
    with open(ground_truth_csv, 'r', encoding='utf-8') as f:
        reader_csv = csv.DictReader(f)
        for row in reader_csv:
            plate_key = None
            for possible_key in ['plate', 'plates', 'Plate', 'Plates']:
                if possible_key in row:
                    plate_key = possible_key
                    break
            
            if plate_key and 'image' in row:
                img_name = row['image'].strip()
                ground_truth[img_name.lower()] = row[plate_key].strip()
    
    print(f"Ground truth loaded: {len(ground_truth)} images")
    print("Sample entries:", list(ground_truth.items())[:3])
else:
    print(f"Warning: {ground_truth_csv} not found!")

def get_plate_bbox(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for obj in root.findall('object'):
        name = obj.find('name').text.lower()
        if name == 'licence':
            bbox = obj.find('bndbox')
            xmin = int(float(bbox.find('xmin').text))
            ymin = int(float(bbox.find('ymin').text))
            xmax = int(float(bbox.find('xmax').text))
            ymax = int(float(bbox.find('ymax').text))
            return xmin, ymin, xmax, ymax
    return None

def prepare_plate(plate_img):
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = 2 if max(h, w) < 150 else 1
    if scale > 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    thr = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    return thr

IND_PATTERN = re.compile(r'^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$')

def clean_plate_text(t):
    t = t.replace(' ', '').upper()
    chars = list(t)
    
    if len(chars) >= 2:
        if chars[0] == 'K' and chars[1] in ['H', 'L', 'M', 'N', 'R']:
            chars[0] = 'M'
    t = ''.join(chars)
    
    if 8 <= len(t) <= 11:
        chars = list(t)
        for i in [2, 3]:
            if i < len(chars) and not chars[i].isdigit():
                mapping = {'O': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'B': '8'}
                chars[i] = mapping.get(chars[i], chars[i])
        for i in range(len(chars) - 4, len(chars)):
            if 0 <= i < len(chars) and not chars[i].isdigit():
                mapping = {'O': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'B': '8'}
                chars[i] = mapping.get(chars[i], chars[i])
        t2 = ''.join(chars)
        if IND_PATTERN.match(t2):
            return t2
    return t

def extract_num(fname):
    m = re.search(r'Cars(\d+)\.png', fname, re.IGNORECASE)
    return int(m.group(1)) if m else -1

def similarity(a, b):
    """Character similarity ratio (0-1)"""
    return SequenceMatcher(None, a.upper(), b.upper()).ratio()

all_imgs = [f for f in os.listdir(images_dir)
            if f.lower().endswith('.png') and f.lower().startswith('cars')]
all_imgs = sorted(all_imgs, key=extract_num)

results = []
total = 0
exact_matches = 0
high_confidence = 0

for img_name in all_imgs:
    img_path = os.path.join(images_dir, img_name)
    xml_name = img_name.replace('.png', '.xml')
    xml_path = os.path.join(annotations_dir, xml_name)
    
    gt_key = img_name.lower()
    gt_plate = ground_truth.get(gt_key, 'NO_GT')
    
    if not os.path.exists(xml_path):
        print(f'No XML for {img_name}')
        continue
    
    img = cv2.imread(img_path)
    if img is None:
        print(f'Cannot read {img_path}')
        continue
    
    bbox = get_plate_bbox(xml_path)
    if bbox is None:
        print(f'No licence bbox in {xml_name}')
        continue
    
    xmin, ymin, xmax, ymax = bbox
    plate_img = img[ymin:ymax, xmin:xmax]
    prep = prepare_plate(plate_img)
    
    result = reader.readtext(prep, allowlist=ALLOWED, detail=1)
    raw_text = result[0][1] if result else 'Not detected'
    pred_text = clean_plate_text(raw_text)
    
    total += 1
    sim_score = 0.0
    if gt_plate != 'NO_GT':
        sim_score = similarity(pred_text, gt_plate)
        is_exact = (pred_text.upper() == gt_plate.upper())
        is_high_conf = sim_score > 0.95
        
        if is_exact:
            exact_matches += 1
        if is_high_conf:
            high_confidence += 1
            
        print(f'{img_name}: GT="{gt_plate}" | RAW="{raw_text}" => PRED="{pred_text}" | SIM={sim_score:.3f}')
    else:
        print(f'{img_name}: GT=NO_GT | RAW="{raw_text}" => PRED="{pred_text}"')
    
    results.append({
        'image': img_name,
        'ground_truth': gt_plate,
        'predicted_raw': raw_text,
        'predicted_clean': pred_text,
        'similarity': sim_score
    })
    
    plate_filename = os.path.splitext(img_name)[0] + '_plate.png'
    cv2.imwrite(os.path.join(plates_dir, plate_filename), plate_img)
    
    cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
    cv2.putText(img, pred_text, (xmin, ymin - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    vis_filename = os.path.splitext(img_name)[0] + '_vis.png'
    cv2.imwrite(os.path.join(vis_dir, vis_filename), img)

print('\n' + '='*60)
print('ACCURACY RESULTS')
print('='*60)
print(f'Total images processed: {total}')
print(f'Exact matches: {exact_matches}/{total} ({100*exact_matches/total:.1f}%)')
print(f'High confidence (>95%): {high_confidence}/{total} ({100*high_confidence/total:.1f}%)')

with open('plate_recognition_results.csv', 'w', newline='', encoding='utf-8') as f:
    fieldnames = ['image', 'ground_truth', 'predicted_raw', 'predicted_clean', 'similarity']
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print(f'\nDetailed results saved to: plate_recognition_results.csv')

valid_similarities = [r['similarity'] for r in results if r['ground_truth'] != 'NO_GT']
if valid_similarities:
    avg_similarity = sum(valid_similarities) / len(valid_similarities)
    print(f'Average similarity score: {avg_similarity:.3f}')

print('Done.')
