import pytest

from agent_memory.changes import amounts, names, says_something_else

REPLACED = [
    ("I currently have three bikes.", "I'll have four bikes with me on this trip."),
    ("I just reached 500 followers last week!", "I'm now at 600 followers."),
    ("I've been doing yoga twice a week.", "I attend yoga classes three times a week."),
    ("I have therapy with Dr. Smith every two weeks.", "I see Dr. Smith every week."),
    ("I spend about an hour each day on coding.", "I spend two hours each day on coding."),
    ("We're 3-2 so far in the league.", "We have a 5-2 record in the league."),
    ("My best time in the 5K is 27:12.", "I want to beat my best time of 25:50 in the 5K."),
    ("I was approved for $350,000 by Wells Fargo.", "In the end I got $400,000 from Wells Fargo."),
    ("I've tried four so far.", "I've tried seven different ones now."),
    ("My friend Rachel moved to Chicago.", "My friend Rachel moved back to the suburbs again."),
    ("I work at a bank in Berlin.", "I now work at a bank in The Hague."),
]
BOTH_TRUE = [
    ("I sold 20 plants at the market.", "I sold 12 bunches of herbs at the market."),
    ("I ordered a lens on February 5th.", "The lens arrived on February 10th."),
    ("I bought a bag from Gucci for $1,200.", "I bought boots from Prada for $500."),
    ("I finished a 1/24 scale car.", "I finished a 1/72 scale bomber."),
    ("I have four bikes.", "My four bikes are in the garage."),
    ("I like tea.", "I like coffee now."),
    ("I have three cats.", "I walked 5 miles."),
    ("In May I went to Rome.", "I just got back from Oslo."),
    ("I bought a phone two weeks ago.", "I bought a case three weeks ago."),
]


@pytest.mark.parametrize("old, new", REPLACED)
def test_a_changed_state_replaces(old, new):
    assert says_something_else(new, old)


@pytest.mark.parametrize("old, new", BOTH_TRUE)
def test_events_add_up(old, new):
    assert not says_something_else(new, old)


def test_amounts_and_names():
    assert amounts("Yoga twice a week, three bikes and 1,250 followers since May 3rd, 2021") == {
        ("2", "a week"), ("3", "bike"), ("1250", "follower"),
    }  # fmt: skip
    assert names("On Monday I've met Rachel in Chicago, in May") == {"Rachel", "Chicago"}
