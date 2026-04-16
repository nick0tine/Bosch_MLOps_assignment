def _process_one_local(sample: Dict[str, str], output_dir: str, img_size: tuple = (224, 224)) -> Dict[str, str]:
    from PIL import Image
    import os
    
    out_base = Path(output_dir)
    
    # Load and process iris left
    il_raw_path = Path(sample["iris_left_path"])
    il_img = Image.open(il_raw_path).convert("L")
    il_img = il_img.resize(img_size)
    il_save_path = out_base / "iris_left" / il_raw_path.with_suffix('.png').name
    il_save_path.parent.mkdir(parents=True, exist_ok=True)
    il_img.save(il_save_path)
    il_rel_path = str(il_save_path.relative_to(out_base))
    
    # Iris right
    ir_raw_path = Path(sample["iris_right_path"])
    ir_img = Image.open(ir_raw_path).convert("L")
    ir_img = ir_img.resize(img_size)
    ir_save_path = out_base / "iris_right" / ir_raw_path.with_suffix('.png').name
    ir_save_path.parent.mkdir(parents=True, exist_ok=True)
    ir_img.save(ir_save_path)
    ir_rel_path = str(ir_save_path.relative_to(out_base))
    
    # Fingerprint
    fp_raw_path = Path(sample["fingerprint_path"])
    fp_img = Image.open(fp_raw_path).convert("RGB")
    fp_img = fp_img.resize(img_size)
    fp_save_path = out_base / "fingerprint" / fp_raw_path.with_suffix('.png').name
    fp_save_path.parent.mkdir(parents=True, exist_ok=True)
    fp_img.save(fp_save_path)
    fp_rel_path = str(fp_save_path.relative_to(out_base))
    
    return {
        "id": sample["id"],
        "fingerprint_path": fp_rel_path,
        "iris_left_path": il_rel_path,
        "iris_right_path": ir_rel_path,
        "split": sample.get("split", "train"),
        "status": "processed",
    }

