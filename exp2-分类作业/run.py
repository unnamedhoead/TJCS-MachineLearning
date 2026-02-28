from model import AdvancedFeatureClassifier, load_your_own_data
import torch
import torch.nn as nn

# 检查GPU可用性
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

if torch.cuda.is_available():
    print(f"GPU名称: {torch.cuda.get_device_name(0)}")
    print(
        f"可用GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

# 预测函数


def predict_new_samples(model_path, new_features, class_names=None):
    """使用训练好的模型预测新样本"""
    # 加载模型
    checkpoint = torch.load(model_path, map_location=device)

    scaler = checkpoint['scaler']
    config = checkpoint['model_config']

    model = AdvancedFeatureClassifier(
        input_dim=config['input_dim'],
        hidden_dims=config['hidden_dims'],
        num_classes=config['num_classes'],
        dropout_rate=config['dropout_rate']
    )

    new_state_dict = {}
    for k, v in checkpoint['model_state_dict'].items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v

    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()

    # 预处理新特征
    new_features_scaled = scaler.transform(new_features)
    features_tensor = torch.FloatTensor(new_features_scaled).to(device)

    # 预测
    with torch.no_grad():
        outputs = model(features_tensor)
        print(outputs)
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)

    predictions = preds.cpu().numpy()
    probabilities = probs.cpu().numpy()

    results = []
    for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
        result = {
            'sample_id': i,
            'predicted_class': pred,
            'confidence': prob[pred],
            'all_probabilities': prob
        }
        if class_names:
            result['predicted_class_name'] = class_names[pred]
        results.append(result)

    return results


num_features = 30

X = load_your_own_data('./image_features_244d.csv', num_features, False)

predictions = predict_new_samples('final_model.pth', X)

for pred in predictions:
    print(f"样本 {pred['sample_id']}: 预测类别 {pred['predicted_class']}, "
          f"置信度 {pred['confidence']:.4f}")
