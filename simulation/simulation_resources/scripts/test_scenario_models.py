"""Select each quad's vehicle model (iris_with_ardupilot or supernova) and generate it with build_world.py."""

import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import build_world
import scenario


class ScenarioModelTests(unittest.TestCase):
    def resolve(self, quads, vtols=None, **kwargs):
        with tempfile.TemporaryDirectory(prefix='aas_model_test_') as temporary:
            path = Path(temporary) / 'scenario.json'
            path.write_text(json.dumps({'world': 'esefex_fbx', 'quads': quads, 'vtols': vtols or []}))
            return scenario.resolve(str(path), **kwargs)

    def test_quads_default_to_the_iris(self):
        drone = self.resolve([{'x': 0, 'y': 0}])['drones'][0]
        self.assertEqual((drone['base_model'], drone['nested_model'], drone['model_name']),
                         ('iris_with_ardupilot', 'iris', 'iris_with_ardupilot_1'))
        self.assertNotIn('model', drone)

    def test_models_can_be_mixed(self):
        drones = self.resolve([{'x': 0, 'y': 0, 'model': 'supernova'}, {'x': 0, 'y': 3}],
                              vtols=[{'x': 0, 'y': 6}])['drones']
        self.assertEqual([d['model_name'] for d in drones], ['supernova_1', 'iris_with_ardupilot_2', 'alti_transition_quad_3'])
        self.assertEqual([d['nested_model'] for d in drones], ['airframe', 'iris', None])

    def test_unknown_or_wrong_type_models_are_rejected(self):
        for quad in ({'x': 0, 'y': 0, 'model': 'f450'}, {'x': 0, 'y': 0, 'model': 'alti_transition_quad'}):
            with self.assertRaisesRegex(scenario.ScenarioError, r'quads\[0\]\.model must be one of'):
                self.resolve([quad])

    def test_vio_bridge_works_on_every_quad_model(self):
        for model in scenario.VEHICLE_MODELS['quad']:
            with self.subTest(model=model):
                drone = self.resolve([{'x': 0, 'y': 0, 'model': model, 'vio_bridge': True}], rcpilot=True)['drones'][0]
                self.assertTrue(drone['vio_bridge'])

    def test_shell_output_lists_each_drones_model(self):
        resolved = self.resolve([{'x': 0, 'y': 0, 'model': 'supernova'}, {'x': 0, 'y': 3}], vtols=[{'x': 0, 'y': 6}])
        self.assertIn('DRONE_MODELS=(supernova iris_with_ardupilot alti_transition_quad)', scenario.to_shell(resolved))

    def test_supernova_model_is_generated_per_drone(self):
        resolved = self.resolve([{'x': 0, 'y': 0}, {'x': 0, 'y': 3, 'model': 'supernova', 'lidar': True}])
        with tempfile.TemporaryDirectory(prefix='aas_model_build_') as output:
            model_dir = Path(build_world.build_vehicle_model(resolved['drones'][1], scenario.RESOURCES_DIR, output))
            text = (model_dir / 'model.sdf').read_text()
            root = ET.fromstring(text)
            self.assertEqual(root.find('model').get('name'), 'supernova_2')
            self.assertEqual(root.findtext('.//fdm_port_in'), '9012')
            self.assertNotRegex(text, r'[>"]/supernova/')  # topics; mesh URIs (model://supernova/...) stay
            self.assertIn('<topic>/supernova_2/drop</topic>', text)
            self.assertIn('<cmd_topic>/supernova_2/gripper/cmd</cmd_topic>', text)
            self.assertIn('/model/supernova_2/model/airframe/model/fog_emitter/', text)
            self.assertIn('<uri>model://d435_2</uri>', text)
            self.assertIn('<uri>model://sensor_lidar_2</uri>', text)
            self.assertTrue((model_dir / 'ardupilot-4.6.params').is_file())

    def test_supernova_references_existing_files(self):
        aircraft = Path(scenario.RESOURCES_DIR) / 'aircraft'
        text = (aircraft / 'vehicles' / 'supernova' / 'model.sdf').read_text()
        uris = [reference for _, reference in scenario.MODEL_FILE_PATTERN.findall(text)]
        self.assertIn('model://supernova/meshes/supernova_prop_cw.stl', uris)
        for uri in uris:
            model, _, path = uri[len('model://'):].partition('/')
            found = [d / model / path for d in aircraft.iterdir() if (d / model / path).exists()]
            self.assertTrue(found, f'{uri} not found in {aircraft}/*/')


if __name__ == '__main__':
    unittest.main()
