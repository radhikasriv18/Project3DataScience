from torch_geometric.data import Data

class MyData(Data):
    def __init__(self, x=None, edge_index=None, y=None):
        super().__init__()
        self.x = x
        self.edge_index = edge_index
        self.y = y

  
    @property
    def __dict__(self):
        
        return {
            "x": self.x,
            "edge_index": self.edge_index,
            "y": self.y
        }
