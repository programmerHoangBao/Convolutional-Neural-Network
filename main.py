from torchvision import transforms
from configs.config import ConfigPrepareData, ConfigTrain, ConfigModel
from models.cnn_model import CNNModel
from services.prepare_data_service import PrepareDataService
from services.train_service import TrainService
from services.model_service import ModelService
from services.predict_service import PredictService


def run_prediction(model, labels, config_prepare, config_train):
    transform = transforms.Compose([
        transforms.Resize(config_prepare.image_size),
        transforms.ToTensor()
    ])

    predict_service = PredictService(
        model=model,
        labels=labels,
        device=config_train.device,
        transform=transform
    )

    # Predict a single image
    image_path = "data/test/COVID19/COVID19(460).jpg"
    result = predict_service.predict_image(image_path)

    print("\nSingle Image Prediction:")
    print(result)

    # Predict all images in a folder
    folder_path = "data/test"
    results = predict_service.predict_folder(
        folder_path=folder_path,
        recursive=True
    )

    print("\nFolder Prediction:")
    for result in results:
        print(result)

def main():
    config_train = ConfigTrain()
    config_prepare = ConfigPrepareData()
    config_model = ConfigModel()
    
    datasets, labels = PrepareDataService.prepare_dataset(
        data_path=config_prepare.data_path,
        image_size=config_prepare.image_size,
        random_rotation=config_prepare.random_rotation
    )
    loaders = PrepareDataService.prepare_loader(
        datasets=datasets, 
        batch_size=config_prepare.batch_size,
        num_workers=config_prepare.num_workers
    )
    model = CNNModel().to(config_train.device)
    train_service = TrainService(
        model=model,
        loader_train=loaders.train,
        loader_test=loaders.test,
        device=config_train.device,
        loss_func=config_train.loss_func,
        learning_rate=config_train.learning_rate,
        momentum=config_train.momentum,
        weight_decay=config_train.weight_decay,
        labels=labels
    )
    train_service.train_model(
        epochs=config_train.epochs, 
        reporting_steps=60,
        save_checkpoint=config_model.save_checkpoint,
        checkpoint_dir=config_model.checkpoint_dir,
        checkpoint_interval=config_model.checkpoint_interval,
        save_training_history=config_model.save_training_history,
        history_path=config_model.history_path
    )
    ModelService.save_model(
        model=train_service.model, 
        file_path=config_model.model_path
    )
    
    # Load model
    model = CNNModel()
    model = ModelService.load_model(
        model=model,
        file_path=config_model.model_path,
        device=config_train.device
    )

    # Prediction
    run_prediction(
        model=model,
        labels=labels,
        config_prepare=config_prepare,
        config_train=config_train
    )
    
if __name__=="__main__":
    main()