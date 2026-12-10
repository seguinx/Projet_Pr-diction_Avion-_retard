
from pydantic import BaseModel, Field
from datetime import date

class FlightInput(BaseModel):
    Origin: str
    Dest: str

    CRSElapsedTime: float = Field(gt=0)
    Distance: float = Field(gt=0)

    OriginState: str
    DestState: str

    DepTimeBlk: str
    ArrTimeBlk: str

    DayofMonth: int = Field(ge=1, le=31)

    Month_sin: float
    Month_cos: float

    DayOfWeek_sin: float
    DayOfWeek_cos: float

    ArrTime_sin: float
    ArrTime_cos: float

class FlightNumberInput(BaseModel):
    flight_number: str = Field(min_length=2, max_length=15)

