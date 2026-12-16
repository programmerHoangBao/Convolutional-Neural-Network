from torch import nn


class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = self.make_features()
        self.classfication_head = nn.Linear(in_features=512, out_features=3)
        
    def make_features(self):
        config = [
            16, 16, 'MP',
            32, 32, 'MP',
            64, 64, 'MP', 
            128, 128, 'MP', 
            256, 256, 256, 'MP', 
            512, 512, 512, 'MP', 
            512, 512, 512, 'MP'
        ]
        layers = []
        c_in = 3
        for c in config:
            if c == 'MP':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                layers += [
                    nn.Conv2d(in_channels=c_in, out_channels=c, kernel_size=3, stride=1, padding=1), 
                    nn.BatchNorm2d(num_features=c), 
                    nn.ReLU6(inplace=True)
                ]
                c_in = c
        return nn.Sequential(*layers)
    
    def forward(self, x):
        out = self.features(x) # (batch_size, 512, 1, 1)
        out = out.view(out.size(0), -1) # (batch_size, 512 x1 x1)
        out = self.classfication_head(out)
        return out