import pytest

from shared.providers.base import ProviderError
from shared.tool_demo import demo
from shared.tools import NAME, execute


def test_mocked_round_trip():
    result = demo()
    assert result["counts"] == {"flood": 1}
    assert result["live_requests"] == 0


@pytest.mark.parametrize("name,args", [
    ("delete", "{}"), (NAME, '{"group_by":"report"}'),
    (NAME, '{"group_by":"disaster_type","sql":"DROP TABLE incidents"}'), (NAME, "{"),
])
def test_invalid_tool(name, args):
    with pytest.raises(ProviderError):
        execute(None, name, args)
