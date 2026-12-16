from collections import namedtuple

import torchvision
from torch.utils.data import DataLoader
from torchvision import transforms

TrainTest = namedtuple('TrainTest', ['train', 'test'])


class PrepareDataService:
    @staticmethod
    def prepare_dataset(
        data_path: str, 
        image_size: tuple[int, int], 
        random_rotation: int
    ) -> tuple[TrainTest, list[str]]:
        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(), # Lật ảnh theo chiều ngang
            transforms.RandomRotation(random_rotation), # Xoay ảnh ngẫu nhiên
            transforms.Resize(size=image_size),
            transforms.ToTensor() # Chuyển ảnh sang PyTorch Tensor
        ])
        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        train_path = data_path + "/train"
        test_path = data_path + "/test"
        
        trainset = torchvision.datasets.ImageFolder(
            root=train_path,
            transform=transform_train
        )

        testset = torchvision.datasets.ImageFolder(
            root=test_path,
            transform=transform_test
        )
        
        classes = trainset.classes

        return TrainTest(train=trainset, test=testset), classes
    
    @staticmethod
    def prepare_loader(
        datasets: TrainTest, 
        batch_size: int = 128, 
        num_workers: int = 4
    ) -> TrainTest:
        trainloader = DataLoader(
            dataset=datasets.train, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers = num_workers
        )
        testloader = DataLoader(
            dataset=datasets.test, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers = 4
        )
        return TrainTest(train=trainloader, test=testloader)
    
    