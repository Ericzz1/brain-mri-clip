import torch


def collate_fn(batch):
    """Custom collate for training/validation."""
    if any(sample is None for sample in batch):
        raise RuntimeError("Dataset returned an invalid sample.")

    batched_images = {}
    all_modalities = set()
    for sample in batch:
        all_modalities.update(sample['images'].keys())

    for modality in sorted(all_modalities):
        mod_images = []
        for sample in batch:
            if modality in sample['images']:
                mod_images.append(sample['images'][modality])
        if len(mod_images) > 0:
            batched_images[modality] = torch.stack(mod_images)

    batched_text_global = [sample['text_global'] for sample in batch]

    batched_targets = {
        'query_text': batch[0]['targets']['query_text'],
        'classification_labels': torch.stack([
            sample['targets']['classification_labels'] for sample in batch
        ]),
        'num_prompts': batch[0]['targets'].get('num_prompts', 1),
    }

    batched_metadata = {
        'case_id': [sample['metadata']['case_id'] for sample in batch],
        'extracted_diseases': [sample['metadata']['extracted_diseases'] for sample in batch],
        'available_modalities': [sample['metadata']['available_modalities'] for sample in batch],
    }

    return {
        'images': batched_images,
        'text_global': batched_text_global,
        'targets': batched_targets,
        'metadata': batched_metadata,
    }
