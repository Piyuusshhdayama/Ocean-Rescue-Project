import unittest
import tempfile

from ocean_rescue.water import (
    evaluate_water_region,
    filter_detections_to_water,
    parse_water_region,
    point_in_water_region,
    load_saved_water_region,
    normalize_water_point,
    save_water_region,
    select_eligible_detections,
)


class SelectEligibleDetectionsTests(unittest.TestCase):
    PERSON = {"track_id": 3, "confidence": 0.9,
              "box": (16, 25, 24, 70), "point": (20, 70)}

    def test_without_polygon_every_tracked_person_is_eligible(self):
        accepted, decisions = select_eligible_detections(
            [self.PERSON], None, (100, 100)
        )
        self.assertEqual(accepted, [self.PERSON])
        self.assertTrue(decisions[0]["accepted"])
        self.assertIn("not applied", decisions[0]["reason"])

    def test_without_polygon_and_without_people_is_empty(self):
        self.assertEqual(select_eligible_detections([], None, (100, 100)), ([], []))

    def test_with_polygon_the_strict_water_rules_still_apply(self):
        polygon = ((0.4, 0.0), (1.0, 0.0), (1.0, 1.0), (0.4, 1.0))
        accepted, decisions = select_eligible_detections(
            [self.PERSON], polygon, (100, 100)
        )
        self.assertEqual(accepted, [])
        self.assertFalse(decisions[0]["accepted"])

    def test_strict_function_contract_is_unchanged(self):
        self.assertEqual(
            filter_detections_to_water([self.PERSON], None, (100, 100)), []
        )


class WaterRegionTests(unittest.TestCase):
    def test_parse_normalized_polygon(self):
        polygon = parse_water_region("0.1, 0.5\n0.9,0.5\n0.9,1.0\n0.1,1.0")
        self.assertEqual(len(polygon), 4)

    def test_empty_polygon_disables_water_membership(self):
        self.assertIsNone(parse_water_region(""))
        self.assertFalse(point_in_water_region((50, 50), None, (100, 100)))

    def test_point_inside_and_outside_polygon(self):
        polygon = ((0.4, 0.4), (0.8, 0.4), (0.8, 0.9), (0.4, 0.9))
        self.assertTrue(point_in_water_region((60, 70), polygon, (100, 100)))
        self.assertFalse(point_in_water_region((20, 70), polygon, (100, 100)))

    def test_invalid_polygon_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least three"):
            parse_water_region("0.1,0.1\n0.9,0.9")
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            parse_water_region("0,0\n1,0\n1,1.1")

    def test_detection_filter_hides_people_outside_or_without_water_polygon(self):
        detections = [
            {
                "track_id": 1,
                "point": (60, 70),
                "box": (55, 55, 65, 75),
            },
            {
                "track_id": 2,
                "point": (20, 70),
                "box": (15, 55, 25, 75),
            },
        ]
        polygon = ((0.4, 0.4), (0.8, 0.4), (0.8, 0.9), (0.4, 0.9))
        self.assertEqual(
            [item["track_id"] for item in filter_detections_to_water(
                detections, polygon, (100, 100)
            )],
            [1],
        )
        self.assertEqual(filter_detections_to_water(detections, None, (100, 100)), [])

    def test_partially_submerged_horizontal_body_uses_box_overlap(self):
        swimmer = {
            "track_id": 3,
            "point": (50, 95),
            "box": (25, 55, 75, 95),
        }
        waterline = ((0.0, 0.7), (1.0, 0.7), (1.0, 1.0), (0.0, 1.0))
        accepted = filter_detections_to_water([swimmer], waterline, (100, 100))
        self.assertEqual(accepted, [swimmer])

    def test_water_filter_reports_exact_rejection_reason_and_overlap(self):
        swimmer = {
            "track_id": 11,
            "point": (50, 95),
            "box": (25, 55, 75, 95),
        }
        eligible, decisions = evaluate_water_region(
            [swimmer],
            ((0.0, 0.0), (0.2, 0.0), (0.2, 1.0), (0.0, 1.0)),
            (100, 100),
        )
        self.assertEqual(eligible, [])
        self.assertEqual(decisions[0]["track_id"], 11)
        self.assertIn("below 25%", decisions[0]["reason"])
        self.assertEqual(decisions[0]["box_overlap_percent"], 0.0)

    def test_unconfigured_region_explains_every_rejection(self):
        eligible, decisions = evaluate_water_region(
            [{"track_id": 5, "point": (10, 10), "box": (2, 2, 18, 18)}],
            None,
            (100, 100),
        )
        self.assertEqual(eligible, [])
        self.assertEqual(decisions[0]["reason"], "water polygon is not configured")

    def test_water_polygon_persists_per_source_and_survives_resize(self):
        source_region = ((0.1, 0.2), (0.9, 0.2), (0.9, 0.8), (0.1, 0.8))
        with tempfile.TemporaryDirectory() as folder:
            save_water_region(folder, "camera-hash", source_region)
            self.assertEqual(
                load_saved_water_region(folder, "camera-hash"), source_region
            )
            self.assertIsNone(load_saved_water_region(folder, "other-camera"))
            self.assertEqual(
                [
                    (round(x * 1280), round(y * 720))
                    for x, y in load_saved_water_region(folder, "camera-hash")
                ],
                [(128, 144), (1152, 144), (1152, 576), (128, 576)],
            )

    def test_click_coordinates_use_actual_rendered_dimensions(self):
        self.assertEqual(
            normalize_water_point((150, 225), (600, 450)),
            (0.25, 0.5),
        )
        with self.assertRaisesRegex(ValueError, "dimensions must be positive"):
            normalize_water_point((5, 5), (0, 100))


if __name__ == "__main__":
    unittest.main()
