def create_image_encoder(config):
    model_type = getattr(config.image, 'model', 'MRViT').lower()
    
    if model_type == 'mrvit':
        from network.vit3d import MRViT
        return MRViT(
            dim=getattr(config.image, 'img_dim', 1024),
            image_size=getattr(config.image, 'image_size', 256),
            patch_size=getattr(config.image, 'patch_size', 16),
            temporal_patch_size=getattr(config.image, 'temporal_patch_size', 2),
            spatial_depth=getattr(config.image, 'spatial_depth', 4),
            temporal_depth=getattr(config.image, 'temporal_depth', 4),
            dim_head=getattr(config.image, 'dim_head', 48),
            heads=getattr(config.image, 'heads', 8),
            modality_types=getattr(config.image, 'modalities', ['T1', 'T2', 'FLAIR']),
            modal_embedding_dim=getattr(config.image, 'modal_embedding_dim', 64),
            checkpoint_grad=True,
        )
    
    if model_type == 'mednext':
        from network.mednext import MedNeXt
        return MedNeXt(
            in_channels=1,
            num_classes=0,
            model_id=getattr(config.image, 'model_size', 'S'),
            dim='3d',
            grn=getattr(config.image, 'grn', True),
            do_res=getattr(config.image, 'do_res', True),
            modality_types=getattr(config.image, 'modalities', ['T1', 'T2', 'FLAIR']),
            modal_embedding_dim=getattr(config.image, 'modal_embedding_dim', 64),
            feature_dim=getattr(config.image, 'img_dim', 1024),
            checkpoint_grad=False,
        )

    raise ValueError(f"Unsupported image model: {model_type}")
