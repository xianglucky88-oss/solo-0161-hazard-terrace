"""Provide a small cohort with tied failures and delayed entry."""
from .records import Observation as O
from .cohort import Cohort
def example():
    return Cohort((O('a','mill',0,2,True,(1.0,0.2)),O('b','mill',0,2,True,(0.3,1.0)),O('c','mill',1,4,False,(0.0,0.1)),O('d','mill',2,5,True,(1.3,-0.4)),O('e','yard',0,3,True,(0.1,1.4)),O('f','yard',0,6,False,(-0.6,0.2)),O('g','yard',1,4,True,(0.8,0.7))))

