import os
from datasets import load_dataset
from transformers import CLIPProcessor

os.environ['HF_DATASETS_OFFLINE'] = "1"
os.environ['HF_HOME'] = '/root/autodl-tmp/huggingface_cache'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DOWNLOAD_ENDPOINT'] = 'https://hf-mirror.com'

processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
cache_dir = "/root/autodl-tmp/.cache"

eurosat = load_dataset("tanganke/eurosat",split='test',cache_dir =cache_dir, download_mode="reuse_dataset_if_exists")
sun=load_dataset("tanganke/sun397",split='test',cache_dir =cache_dir, download_mode="reuse_dataset_if_exists")
cars=load_dataset("tanganke/stanford_cars",split='test',cache_dir =cache_dir, download_mode="reuse_dataset_if_exists")
resisc=load_dataset("tanganke/resisc45",split='test',cache_dir =cache_dir, download_mode="reuse_dataset_if_exists")
svhn= load_dataset("ufldl-stanford/svhn", "cropped_digits",split='test',cache_dir =cache_dir, download_mode="reuse_dataset_if_exists")
gtsrb=load_dataset("tanganke/gtsrb",split='test',cache_dir =cache_dir, download_mode="reuse_dataset_if_exists")
mnist= load_dataset("ylecun/mnist",split='test',cache_dir =cache_dir, download_mode="reuse_dataset_if_exists")
dtd = load_dataset("tanganke/dtd",split='test',cache_dir =cache_dir, download_mode="reuse_dataset_if_exists")

vision_tasks = ['sun', 'cars', 'resisc', 'eurosat', 'svhn', 'gtsrb', 'mnist', 'dtd']
vision_datasets = [sun, cars, resisc, eurosat, svhn, gtsrb, mnist, dtd]

def data_templates(task):
    """
    generate templates for each task
    :param task:
    :return:
    """
    if task =='eurosat':
        templates = [
            lambda c: f"a centered satellite photo of {c}.",
            lambda c: f"a centered satellite photo of a {c}.",
            lambda c: f"a centered satellite photo of the {c}.",
        ]
    elif task == 'sun':
        templates = [
            lambda c: f"a photo of a {c}.",
            lambda c: f"a photo of the {c}.",
        ]
    elif task == 'cars':
        templates = [
            lambda c: f"a photo of a {c}.",
            lambda c: f"a photo of the {c}.",
            lambda c: f"a photo of my {c}.",
            lambda c: f"i love my {c}!",
            lambda c: f"a photo of my dirty {c}.",
            lambda c: f"a photo of my clean {c}.",
            lambda c: f"a photo of my new {c}.",
            lambda c: f"a photo of my old {c}.",
        ]
    elif task == 'resisc':
        templates = [
            lambda c: f"satellite imagery of {c}.",
            lambda c: f"aerial imagery of {c}.",
            lambda c: f"satellite photo of {c}.",
            lambda c: f"aerial photo of {c}.",
            lambda c: f"satellite view of {c}.",
            lambda c: f"aerial view of {c}.",
            lambda c: f"satellite imagery of a {c}.",
            lambda c: f"aerial imagery of a {c}.",
            lambda c: f"satellite photo of a {c}.",
            lambda c: f"aerial photo of a {c}.",
            lambda c: f"satellite view of a {c}.",
            lambda c: f"aerial view of a {c}.",
            lambda c: f"satellite imagery of the {c}.",
            lambda c: f"aerial imagery of the {c}.",
            lambda c: f"satellite photo of the {c}.",
            lambda c: f"aerial photo of the {c}.",
            lambda c: f"satellite view of the {c}.",
            lambda c: f"aerial view of the {c}.",
        ]
    elif task == 'svhn' or task == 'mnist':
        templates = [
            lambda c: f'a photo of the number: "{c}".',
        ]
    elif task == 'gtsrb':
        templates = [
            lambda c: f'a zoomed in photo of a "{c}" traffic sign.',
            lambda c: f'a centered photo of a "{c}" traffic sign.',
            lambda c: f'a close up photo of a "{c}" traffic sign.',
        ]
    elif task == 'dtd':
        templates = [
            lambda c: f"a photo of a {c} texture.",
            lambda c: f"a photo of a {c} pattern.",
            lambda c: f"a photo of a {c} thing.",
            lambda c: f"a photo of a {c} object.",
            lambda c: f"a photo of the {c} texture.",
            lambda c: f"a photo of the {c} pattern.",
            lambda c: f"a photo of the {c} thing.",
            lambda c: f"a photo of the {c} object.",
        ]
    else:
        raise ValueError(f"Task {task} is not supported.")
    return templates

def data_texts(dataset):
    """
    generate text for each task
    :param task:
    :param dataset:
    :return:
    """

    dataset_task_map={
        eurosat: 'eurosat',
        sun: 'sun',
        cars: 'cars',
        resisc: 'resisc',
        svhn: 'svhn',
        gtsrb: 'gtsrb',
        mnist: 'mnist',
        dtd: 'dtd',
    }

    task=dataset_task_map[dataset]
    templates=data_templates(task)
    classes=dataset.features["label"].names

    texts=[]
    for c in classes:
        class_templates = [t(c) for t in templates]
        texts.append(class_templates)
    #[num_classes, num_templates]
    return texts

