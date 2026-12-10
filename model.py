from torch import nn

# Définition de quatre blocs convolutifs suivis d’un classifieur à cinq sorties.
class BlocCNN(nn.Module):
    def __init__(self, entrees, sorties):
        super().__init__()
        self.reseau = nn.Sequential(
            nn.Conv1d(entrees, sorties, kernel_size=7, padding=3),
            nn.BatchNorm1d(sorties), nn.ReLU(inplace=True),
            nn.Conv1d(sorties, sorties, kernel_size=5, padding=2),
            nn.BatchNorm1d(sorties), nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )
    def forward(self, x):
        return self.reseau(x)

class CardioLensCNN1D(nn.Module):
    def __init__(self, nb_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            BlocCNN(12,32), BlocCNN(32,64),
            BlocCNN(64,128), BlocCNN(128,128),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifieur = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(128,nb_classes)
        )
    def forward(self,x):
        return self.classifieur(self.features(x))

