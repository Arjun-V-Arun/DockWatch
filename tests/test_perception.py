from dockwatch.perception import detections_from_vlm, parse_json_reply, parse_text_frame


def labels(text):
    return [(d.kind, d.label) for d in parse_text_frame(text)]


def test_truck_parsed_with_colour_make_and_category():
    d = parse_text_frame("a blue Ford F150 pickup truck parked")[0]
    assert (d.kind, d.label, d.action) == ("vehicle", "blue Ford F150", "parked")
    assert d.attrs["category"] == "truck"


def test_spelling_variants_normalise_to_one_label():
    for text in ["a blue Ford F-150 pickup leaving", "a blue pickup truck (Ford F150) entering", "Blue FORD F150"]:
        assert labels(text)[0] == ("vehicle", "blue Ford F150")


def test_several_objects_in_one_frame():
    assert labels("a grey Honda City sedan parked; a stray dog sniffing around") == [
        ("vehicle", "grey Honda City"), ("animal", "dog")]


def test_person_attributes_and_roles():
    assert labels("a figure in a dark hoodie crouching by the fence") == [("person", "person in dark hoodie")]
    assert labels("a security guard in uniform at the gate booth") == [("person", "security guard")]
    d = parse_text_frame("a worker in a hi-vis vest refuelling a jerry can")[0]
    assert d.attrs["role"] == "worker"


def test_hazard_outranks_everything_and_gate_state():
    assert labels("thick grey smoke rising from the garage roof") == [("hazard", "smoke")]
    assert labels("the main gate left open, no one around") == [("gate", "gate open")]


def test_empty_scene_gives_no_detections():
    assert labels("Main gate closed, no activity") == []


def test_unknown_object_is_kept_not_dropped():
    assert labels("a strange glowing orb hovering")[0][0] == "unknown"


def test_brief_style_prefix_is_ignored():
    assert labels("Frame 0001 | 2026-12-18 09:00:00 | blue truck at gate")[0] == ("vehicle", "blue truck")


def test_vlm_json_goes_through_the_same_normaliser():
    reply = '```json\n{"description": "Two cars parked", "objects": [{"kind": "vehicle", "color": "Blue", ' \
            '"make": "Ford F-150", "type": "pickup", "count": 1}, {"kind": "person", "clothing": "dark hoodie"}]}\n```'
    dets = detections_from_vlm(parse_json_reply(reply))
    assert [(d.kind, d.label) for d in dets] == [("vehicle", "blue Ford F150"), ("person", "person in dark hoodie")]


def test_bad_vlm_reply_does_not_crash():
    assert parse_json_reply("sorry, I cannot see the image")["objects"] == []


def test_reasoning_model_think_block_is_ignored():
    reply = '<think>The user wants {json}. I see a white van.</think>\n{"description": "A white van", ' \
            '"objects": [{"kind": "vehicle", "color": "white", "type": "van"}]}'
    assert parse_json_reply(reply)["objects"][0]["type"] == "van"
