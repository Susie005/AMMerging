import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from data import data_texts

device = "cuda" if torch.cuda.is_available() else "cpu"


def evaluate_vision_classification(model, processor, dataset, seed=42):
    """
    Args:
      model:
      processor:
      dataset:
      :param seed:
    """
    model.to(device)
    texts = data_texts(dataset)

    # texts=dataset.features["label"].names

    def collate_fn(batch):
        images = [item['image'] for item in batch]
        flatten_texts = [text for class_texts in texts for text in class_texts]
        inputs = processor(
            text=flatten_texts,
            images=images,
            return_tensors='pt',
            padding=True
        )
        inputs['label'] = torch.tensor([item["label"] for item in batch])
        return inputs

    dataset = dataset.shuffle(seed=seed)
    max_nums = 1000
    if len(dataset) > max_nums:
        dataset = dataset.select(range(max_nums))

    dataloader = DataLoader(dataset, batch_size=32, collate_fn=collate_fn)
    all_preds = []
    all_labels = []
    acc = 0
    for batch in tqdm(dataloader):
        with torch.no_grad():
            outputs = model(
                input_ids=batch['input_ids'].to(device),
                attention_mask=batch['attention_mask'].to(device),
                pixel_values=batch['pixel_values'].to(device)
            )
            preds = outputs.logits_per_image.argmax(-1) // len(texts[0])

            labels = batch['label']
            batch_acc = sum(pred == label for pred, label in zip(preds, labels)).int()
            acc += batch_acc
            all_preds.extend(preds)
            all_labels.extend(labels)

    # print(all_preds)
    # print(len(all_preds))
    # acc=sum(all_preds==all_labels)
    acc = acc / len(all_preds)
    return acc

