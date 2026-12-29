from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    box_class: int # 0-record, 1-act number, 2-year
    act_num: int # when box_class==1
    year: int # when box_class==2

    @property
    def width(self):
        return self.x2-self.x1

    @property
    def height(self):
        return self.y2-self.y1

    def scale(self, scale_x,scale_y) -> "Box":
        return replace(self,x1=self.x1*scale_x,
                            y1=self.y1*scale_y,
                            x2=self.x2*scale_x,
                            y2=self.y2*scale_y)
