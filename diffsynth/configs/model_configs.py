"""Model registry for the PhyStory Wan2.2 TI2V 5B inference stack."""


WAN22_TI2V_5B_CONFIGS = [
    {
        # models_t5_umt5-xxl-enc-bf16.pth shipped with Wan2.2-TI2V-5B.
        "model_hash": "9c8818c2cbea55eca56c7b447df170da",
        "model_name": "wan_video_text_encoder",
        "model_class": "diffsynth.models.wan_video_text_encoder.WanTextEncoder",
    },
    {
        # diffusion_pytorch_model-*.safetensors from Wan2.2-TI2V-5B.
        "model_hash": "1f5ab7703c6fc803fdded85ff040c316",
        "model_name": "wan_video_dit",
        "model_class": "diffsynth.models.wan_video_dit.WanModel",
        "extra_kwargs": {
            "patch_size": [1, 2, 2],
            "in_dim": 48,
            "dim": 3072,
            "ffn_dim": 14336,
            "freq_dim": 256,
            "text_dim": 4096,
            "out_dim": 48,
            "num_heads": 24,
            "num_layers": 30,
            "eps": 1e-6,
            "seperated_timestep": True,
            "fuse_vae_embedding_in_latents": True,
        },
    },
    {
        # Wan2.2_VAE.pth from Wan2.2-TI2V-5B.
        "model_hash": "e1de6c02cdac79f8b739f4d3698cd216",
        "model_name": "wan_video_vae",
        "model_class": "diffsynth.models.wan_video_vae.WanVideoVAE38",
        "state_dict_converter": (
            "diffsynth.utils.state_dict_converters.wan_video_vae."
            "WanVideoVAEStateDictConverter"
        ),
    },
]


MODEL_CONFIGS = WAN22_TI2V_5B_CONFIGS
