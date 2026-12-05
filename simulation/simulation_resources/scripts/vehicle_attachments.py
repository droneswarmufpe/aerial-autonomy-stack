"""
Optional parts that build_world.py adds to a vehicle model when the drone's scenario field of the same name is true
(e.g. "payload"). Python standard library only, like scenario.py, which validates these fields.

A vehicle model.sdf that can carry an attachment declares, in its nested model (the top model if it has none):
  - <frame name="<mount>">: where the attachment goes; its parts are posed relative_to it
  - the slots in SLOTS, as <!--<slot>--> comments; build_world.py fills them with the enabled attachments' parts, or
    removes them

To add an attachment: add an Attachment to ATTACHMENTS, keyed by its scenario field, and the mount frame to each
model in its servos. scenario.py then accepts the field: true by default on those models, rejected on the others.
"""

from dataclasses import dataclass
import re

SLOTS = {
    'ATTACHMENTS_PLACEHOLDER': 'links, joints and model plugins, in the nested model',
    'ATTACHMENT_CONTROLS_PLACEHOLDER': "<control> channels, in the ArduPilotPlugin",
    'ATTACHMENT_PLUGINS_PLACEHOLDER': 'system plugins, at the end of the top model',
}


@dataclass(frozen=True)
class Attachment:
    description: str
    mount: str  # Name of the <frame> the vehicle declares for it
    servos: dict  # Vehicle model that can carry it: SERVO output that commands it (DO_SET_SERVO), or None
    parts: dict  # Slot: SDF fragment, formatted with name, nested (model names), mount, and channel (servo - 1)


# The droppable grenade with smoke. DO_SET_SERVO <servo> <PWM >= 2000> -> /{name}/gripper/cmd (the plugin clamps the PWM
# to servo_min..servo_max, so 2000 and above give 2000) -> /{name}/drop (DetachableJoint) and the smoke on.
GRENADE = Attachment(
    description='droppable grenade with smoke',
    mount='payload_mount',
    servos={'iris_with_ardupilot': 9, 'supernova': 5},
    parts={
        'ATTACHMENTS_PLACEHOLDER': """\
      <include>
        <uri>model://grenade</uri>
        <name>B1</name>
        <pose relative_to="{mount}">0 0 0 1.5707 0 0</pose>
      </include>
      <include>
        <uri>model://fog_generator</uri>
        <name>fog_emitter</name>
        <pose relative_to="{mount}">0 0 0 0 0 0</pose>
      </include>
      <joint name="fog_joint" type="fixed">
        <parent>B1::link</parent>
        <child>fog_emitter::fog_link</child>
      </joint>
      <plugin filename="gz-sim-detachable-joint-system" name="gz::sim::systems::DetachableJoint">
        <parent_link>base_link</parent_link>
        <child_model>B1</child_model>
        <child_link>link</child_link>
        <topic>/{name}/drop</topic>
      </plugin>
""",
        # A COMMAND channel only relays the servo value to cmd_topic, but the plugin still requires an existing joint
        'ATTACHMENT_CONTROLS_PLACEHOLDER': """\
      <control channel="{channel}">
        <type>COMMAND</type>
        <jointName>{nested}::fog_joint</jointName>
        <cmd_topic>/{name}/gripper/cmd</cmd_topic>
        <multiplier>2000</multiplier>
        <servo_min>1000</servo_min>
        <servo_max>2000</servo_max>
        <offset>0</offset>
      </control>
""",
        'ATTACHMENT_PLUGINS_PLACEHOLDER': """\
    <plugin filename="gz-sim-particle-emitter-system" name="gz::sim::systems::ParticleEmitter">
    </plugin>
    <plugin filename="gz-sim-triggered-publisher-system" name="gz::sim::systems::TriggeredPublisher">
      <input type="gz.msgs.Double" topic="/{name}/gripper/cmd">
        <match field="data">2000</match>
      </input>
      <output type="gz.msgs.Empty" topic="/{name}/drop"/>
    </plugin>
    <plugin filename="gz-sim-triggered-publisher-system" name="gz::sim::systems::TriggeredPublisher">
      <input type="gz.msgs.Double" topic="/{name}/gripper/cmd">
        <match field="data">2000</match>
      </input>
      <output type="gz.msgs.ParticleEmitter" topic="/model/{name}/model/{nested}/model/fog_emitter/link/fog_link/particle_emitter/emitter/cmd">
        emitting: {{data: true}}
      </output>
    </plugin>
""",
    },
)

ATTACHMENTS = {
    # Scenario field: attachment
    'payload': GRENADE,
}


def insert_attachments(text, drone):
    """Fill the vehicle model's slots with the parts of the drone's enabled attachments, then remove the slot comments.

    text must already use the drone's names (model_name), as its parts are written with them.
    """
    parts = {slot: '' for slot in SLOTS}
    for field, attachment in ATTACHMENTS.items():
        if not drone[field]:
            continue
        if f'<frame name="{attachment.mount}">' not in text:
            raise ValueError(f"{drone['base_model']} has no <frame name=\"{attachment.mount}\"> for its {field}")
        servo = attachment.servos[drone['base_model']]
        values = {'name': drone['model_name'], 'nested': drone['nested_model'], 'mount': attachment.mount,
                  'channel': None if servo is None else servo - 1}
        for slot, fragment in attachment.parts.items():
            parts[slot] += fragment.format(**values)
    for slot, content in parts.items():
        pattern = re.compile(rf'^[^\n]*<!--{slot}-->[^\n]*\n', re.MULTILINE)
        if content and not pattern.search(text):
            raise ValueError(f"{drone['base_model']} has no <!--{slot}--> for its attachments")
        text = pattern.sub(lambda _: content, text)
    return text
