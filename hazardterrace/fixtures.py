"""Provide small cohorts: tied failures with delayed entry, and a fleet."""
from .records import Observation as O
from .cohort import Cohort

def example():
    return Cohort((O('a','mill',0,2,True,(1.0,0.2)),O('b','mill',0,2,True,(0.3,1.0)),O('c','mill',1,4,False,(0.0,0.1)),O('d','mill',2,5,True,(1.3,-0.4)),O('e','yard',0,3,True,(0.1,1.4)),O('f','yard',0,6,False,(-0.6,0.2)),O('g','yard',1,4,True,(0.8,0.7))))

def fleet():
    """Follow-up records for the fleet, ending at the common prediction time.

    Devices span both strata and three production batches.  Device ``h1`` was
    observed at two sites, so its record arrives in two pieces that must be
    recognised as one device.  Every final interval is censored: the whole
    fleet is normal at time 3.
    """
    return Cohort((
        O('h1','mill',0,1,False,(0.4,0.1)),
        O('h1','mill',1,3,False,(0.4,0.1)),
        O('h2','mill',0,3,False,(1.0,0.5)),
        O('h3','mill',0,3,False,(1.2,-0.3)),
        O('h4','mill',1,3,False,(0.5,0.8)),
        O('h5','yard',0,3,False,(0.2,0.4)),
        O('h6','yard',0,3,False,(0.9,0.6)),
        O('h7','yard',0,3,False,(-0.2,1.1)),
        O('h8','yard',1,3,False,(0.7,0.3)),
    ))

def fleet_members():
    """Devices present at time 3 with their queried covariates."""
    from .joint import FleetMember
    return (
        FleetMember('h1','batch-a',(0.4,0.1)),
        FleetMember('h2','batch-a',(1.0,0.5)),
        FleetMember('h3','batch-a',(1.2,-0.3)),
        FleetMember('h4','batch-b',(0.5,0.8)),
        FleetMember('h5','batch-b',(0.2,0.4)),
        FleetMember('h6','batch-b',(0.9,0.6)),
        FleetMember('h7','batch-c',(-0.2,1.1)),
        FleetMember('h8','batch-c',(0.7,0.3)),
    )
