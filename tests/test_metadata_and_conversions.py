"""What decorators say reaches the app, and values of registered types are converted."""

from datetime import date, datetime
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Optional

import pytest

from uf import (
    FunctionGroup,
    FunctionSpecStore,
    InputTransformRegistry,
    RjsfFieldConfig,
    field_config,
    get_field_config,
    group,
    hidden,
    mk_grouped_app,
    mk_rjsf_app,
    ui_config,
    with_example,
)
from uf.templates import generate_index_html

testclient = pytest.importorskip("fastapi.testclient")


def _client(funcs, **kwargs):
    app = mk_rjsf_app(funcs, **kwargs)
    return testclient.TestClient(app, raise_server_exceptions=False)


# ------------------------------------------------------------------------- Metadata


@ui_config(title="Sign up", description="Make an account", order=2)
@group("Users")
@field_config(email=get_field_config("email"), bio=RjsfFieldConfig(widget="textarea"))
@with_example("a@b.org", bio="Hi")
def register(email: str, bio: str = ""):
    """The docstring."""


@ui_config(group="Users", order=1)
def find(name: str):
    """Find a user."""


@hidden
def secret(x: int) -> int:
    return x


def plain(x: int):
    """Do it."""


def test_field_settings_and_examples_are_in_the_spec():
    spec = _client([register]).get("/api/functions/register/spec").json()
    email, bio = (spec["schema"]["properties"][name] for name in ("email", "bio"))
    assert (email["format"], email["examples"]) == ("email", ["a@b.org"])
    assert bio["examples"] == ["Hi"]
    assert spec["uiSchema"]["email"]["ui:widget"] == "email"
    assert spec["uiSchema"]["email"]["ui:autofocus"] is True  # what ju said is kept
    assert spec["uiSchema"]["bio"]["ui:widget"] == "textarea"
    assert spec["schema"]["title"] == "Sign up"
    assert spec["schema"]["description"] == spec["description"] == "Make an account"


def test_metadata_without_ju(monkeypatch):
    monkeypatch.setattr("uf.specs._import_func_to_form_spec", lambda: None)
    spec = FunctionSpecStore([register])["register"]
    assert spec["schema"]["properties"]["email"]["format"] == "email"
    assert (spec["title"], spec["group"]) == ("Sign up", "Users")


def test_metadata_is_seen_through_a_partial():
    spec = FunctionSpecStore([partial(register, bio="")])["register"]
    assert spec["title"] == "Sign up"
    assert spec["schema"]["properties"]["email"]["format"] == "email"


def test_a_ui_schema_factory_wins_over_decorators():
    factory = lambda func: {"bio": {"ui:widget": "text"}}
    spec = FunctionSpecStore([register], ui_schema_factory=factory)["register"]
    assert spec["uiSchema"]["bio"] == {"ui:widget": "text"}


def test_an_example_that_does_not_fit_is_left_out():
    odd = with_example(1, 2, 3)(plain)
    other = with_example(x={1})(plain)
    for func in (odd, other):
        spec = FunctionSpecStore([func])["plain"]
        assert "examples" not in spec["schema"]["properties"]["x"]


def _sidebar(app_or_specs):
    specs = getattr(app_or_specs, "function_specs", app_or_specs)
    html = generate_index_html(specs).split('<div id="main">')[0].split("<body>")[1]
    lines = [line.strip() for line in html.splitlines()]
    starts = ('<div class="function-name">', '<h3 class="function-group">')
    return [x[len(s) : x.index("</")] for x in lines for s in starts if x.startswith(s)]


def test_the_sidebar_shows_titles_and_groups_and_not_hidden_functions():
    client = _client([register, secret, find, plain])
    assert _sidebar(client.app) == ["plain", "Users", "find", "Sign up"]
    assert client.post("/secret", json={"x": 3}).json() == 3  # still served


def test_the_sidebar_shows_the_groups_of_a_grouped_app():
    groups = [
        FunctionGroup("Last", [plain], order=2),
        FunctionGroup("First", {"look": find, "add": register}, order=1),
    ]
    expected = ["First", "look", "Sign up", "Last", "plain"]
    assert _sidebar(mk_grouped_app(groups)) == expected


def test_stacked_decorators_add_up():
    from uf import get_ui_config

    @ui_config(title="Outer", fields={"a": RjsfFieldConfig(title="A")})
    @hidden
    @ui_config(title="Inner", icon="i", fields={"b": RjsfFieldConfig(title="B")})
    def func(a, b): ...

    config = get_ui_config(func)
    assert (config["title"], config["icon"], config["hidden"]) == ("Outer", "i", True)
    assert list(config["fields"]) == ["b", "a"]


# ---------------------------------------------------------------------- Conversions


def types_of(
    when: datetime,
    path: "Path" = Path("x"),
    price: Optional[Decimal] = None,
    text: str = "",
) -> list:
    return [type(x).__mro__[-2].__name__ for x in (when, path, price, text)]


def shift(day: date, by: Decimal = Decimal("0.1")):
    return {"day": day, "all": (by, [Path("a") / "b"])}


async def later(when: datetime) -> datetime:
    return when.replace(year=2000)


class Echo:
    def __call__(self, when: "datetime"):
        return type(when).__name__


def test_inputs_and_results_of_registered_types_are_converted():
    client = _client([types_of, shift, later, Echo()])
    when = "2024-01-02T03:04:05"
    args = {"when": when, "path": "a/b", "price": 1.1, "text": when}
    assert client.post("/types_of", json=args).json()[0] == "date"
    assert client.post("/types_of", json=args).json()[2:] == ["Decimal", "str"]
    assert client.post("/types_of", json={"when": when}).json()[2] == "NoneType"
    assert client.post("/shift", json={"day": "2024-01-02", "by": 0.1}).json() == {
        "day": "2024-01-02",
        "all": [0.1, ["a/b"]],
    }
    assert client.post("/later", json={"when": when}).json() == "2000-01-02T03:04:05"
    assert client.post("/Echo", json={"when": when}).json() == "datetime"


def test_a_datetime_ending_with_z_is_read():
    json = {"when": "2024-01-02T03:04:05.000Z"}
    answer = _client([later]).post("/later", json=json).json()
    assert answer == "2000-01-02T03:04:05+00:00"


def test_decimals_are_read_as_they_are_written():
    double = lambda x: str(2 * x)
    double.__annotations__ = {"x": Decimal}
    assert _client({"double": double}).post("/double", json={"x": 1.1}).json() == "2.2"


def test_a_value_that_does_not_convert_is_the_callers_error():
    answer = _client([later]).post("/later", json={"when": "soon"})
    assert answer.status_code == 422
    assert answer.json()["detail"] == "Parameter 'when' is not a valid datetime"


def test_own_conversions_replace_the_default_ones():
    class Point:
        def __init__(self, x):
            self.x = x

    def move(p: Point, when: datetime) -> Point:
        assert isinstance(when, str)
        return Point(p.x + 1)

    registry = InputTransformRegistry()
    registry.register_type(Point, to_json=lambda p: {"at": p.x}, from_json=Point)
    client = _client(
        [move],
        input_trans=registry.mk_input_trans_for_funcs([move]),
        output_trans=registry.mk_output_trans(),
    )
    assert client.post("/move", json={"p": 1, "when": "now"}).json() == {"at": 2}
