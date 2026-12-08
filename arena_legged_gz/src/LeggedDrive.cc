#include "arena_legged_gz/LeggedDrive.hh"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gz/common/Console.hh>
#include <gz/math/Vector3.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/components/AngularVelocityCmd.hh>
#include <gz/sim/components/JointForceCmd.hh>
#include <gz/sim/components/JointPosition.hh>
#include <gz/sim/components/JointPositionReset.hh>
#include <gz/sim/components/JointVelocity.hh>
#include <gz/sim/components/JointVelocityReset.hh>
#include <gz/sim/components/LinearVelocityCmd.hh>
#include <gz/sim/components/PoseCmd.hh>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

namespace arena_legged_gz
{

namespace
{
struct DriveJoint
{
  std::string name;
  gz::sim::Entity entity{gz::sim::kNullEntity};
  double kp{0.0};
  double kd{0.0};
  double effort{0.0};
  double target{0.0};
  double initial{0.0};
};

std::string NodeName(const std::string & _model)
{
  std::string name = "legged_drive_";
  for (const char c : _model) {
    name += std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
  }
  return name;
}
}  // namespace

class LeggedDrivePrivate
{
public:
  void OnCommand(const sensor_msgs::msg::JointState & _msg);
  void Spin();

  gz::sim::Entity model{gz::sim::kNullEntity};
  bool baseStopped{false};
  std::vector<DriveJoint> joints;
  std::unordered_map<std::string, std::size_t> index;
  std::mutex mutex;
  std::unordered_map<std::size_t, double> pending;
  rclcpp::Node::SharedPtr node;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr subscription;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr statePublisher;
  sensor_msgs::msg::JointState state;
  std::thread spinThread;
  std::atomic<bool> stop{false};
};

void LeggedDrivePrivate::OnCommand(const sensor_msgs::msg::JointState & _msg)
{
  const std::size_t count = std::min(_msg.name.size(), _msg.position.size());
  std::lock_guard<std::mutex> lock(this->mutex);
  for (std::size_t i = 0; i < count; ++i) {
    const auto found = this->index.find(_msg.name[i]);
    if (found != this->index.end() && std::isfinite(_msg.position[i])) {
      this->pending[found->second] = _msg.position[i];
    }
  }
}

void LeggedDrivePrivate::Spin()
{
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(this->node);
  while (rclcpp::ok() && !this->stop) {
    executor.spin_once(std::chrono::milliseconds(100));
  }
  executor.remove_node(this->node);
}

LeggedDrive::LeggedDrive()
: dataPtr(std::make_unique<LeggedDrivePrivate>())
{
}

LeggedDrive::~LeggedDrive()
{
  this->dataPtr->stop = true;
  if (this->dataPtr->spinThread.joinable()) {
    this->dataPtr->spinThread.join();
  }
}

void LeggedDrive::Configure(
  const gz::sim::Entity & _entity,
  const std::shared_ptr<const sdf::Element> & _sdf,
  gz::sim::EntityComponentManager & _ecm,
  gz::sim::EventManager &)
{
  auto & data = *this->dataPtr;
  data.model = _entity;
  const gz::sim::Model model(_entity);
  const std::string modelName = model.Name(_ecm);
  for (auto element = _sdf->FindElement("joint"); element; element = element->GetNextElement("joint")) {
    const auto name = element->Get<std::string>("name", "");
    const auto kp = element->Get<double>("kp", 0.0);
    const auto kd = element->Get<double>("kd", 0.0);
    const auto effort = element->Get<double>("effort", 0.0);
    const auto initial = element->Get<double>("initial", 0.0);
    if (!name.second || !kp.second || !kd.second || !effort.second || !initial.second) {
      gzerr << "LeggedDrive: model " << modelName << " declares a joint without name, kp, kd, effort and initial" << std::endl;
      continue;
    }
    DriveJoint joint{name.first, model.JointByName(_ecm, name.first), kp.first, kd.first, effort.first, initial.first, initial.first};
    if (joint.entity == gz::sim::kNullEntity) {
      gzerr << "LeggedDrive: model " << modelName << " has no joint " << joint.name << std::endl;
      continue;
    }
    _ecm.CreateComponent(joint.entity, gz::sim::components::JointPosition());
    _ecm.CreateComponent(joint.entity, gz::sim::components::JointVelocity());
    data.index.emplace(joint.name, data.joints.size());
    data.joints.push_back(joint);
  }

  const auto topic = _sdf->Get<std::string>("command_topic", "");
  if (!topic.second || topic.first.empty()) {
    gzerr << "LeggedDrive: model " << modelName << " declares no command_topic, its joints hold their initial positions" << std::endl;
    return;
  }
  if (!rclcpp::ok()) {
    rclcpp::init(0, nullptr);
  }
  data.node = std::make_shared<rclcpp::Node>(NodeName(modelName));
  data.subscription = data.node->create_subscription<sensor_msgs::msg::JointState>(
    topic.first, rclcpp::QoS(10),
    [&data](const sensor_msgs::msg::JointState & _msg) {data.OnCommand(_msg);});
  const auto stateTopic = _sdf->Get<std::string>("state_topic", "");
  if (stateTopic.second && !stateTopic.first.empty()) {
    data.statePublisher = data.node->create_publisher<sensor_msgs::msg::JointState>(stateTopic.first, rclcpp::QoS(10));
    for (const auto & joint : data.joints) {
      data.state.name.push_back(joint.name);
    }
    data.state.position.resize(data.joints.size());
    data.state.velocity.resize(data.joints.size());
  } else {
    gzerr << "LeggedDrive: model " << modelName << " declares no state_topic, it publishes no joint states" << std::endl;
  }
  data.spinThread = std::thread(&LeggedDrivePrivate::Spin, &data);
  gzmsg << "LeggedDrive: model " << modelName << " drives " << data.joints.size() << " joints from " << topic.first << " and publishes them on " << stateTopic.first << std::endl;
}

void LeggedDrive::PreUpdate(
  const gz::sim::UpdateInfo &,
  gz::sim::EntityComponentManager & _ecm)
{
  auto & data = *this->dataPtr;
  if (_ecm.Component<gz::sim::components::WorldPoseCmd>(data.model) != nullptr) {
    {
      std::lock_guard<std::mutex> lock(data.mutex);
      data.pending.clear();
    }
    for (auto & joint : data.joints) {
      joint.target = joint.initial;
      _ecm.SetComponentData<gz::sim::components::JointPositionReset>(joint.entity, {joint.initial});
      _ecm.SetComponentData<gz::sim::components::JointVelocityReset>(joint.entity, {0.0});
      _ecm.SetComponentData<gz::sim::components::JointForceCmd>(joint.entity, {0.0});
    }
    // physics applies a model velocity command every step while it exists, so it lives only as long as the pose command
    _ecm.SetComponentData<gz::sim::components::LinearVelocityCmd>(data.model, gz::math::Vector3d::Zero);
    _ecm.SetComponentData<gz::sim::components::AngularVelocityCmd>(data.model, gz::math::Vector3d::Zero);
    data.baseStopped = true;
    return;
  }
  if (data.baseStopped) {
    _ecm.RemoveComponent<gz::sim::components::LinearVelocityCmd>(data.model);
    _ecm.RemoveComponent<gz::sim::components::AngularVelocityCmd>(data.model);
    data.baseStopped = false;
  }
  {
    std::lock_guard<std::mutex> lock(data.mutex);
    for (const auto & [joint, target] : data.pending) {
      data.joints[joint].target = target;
    }
    data.pending.clear();
  }
  for (const auto & joint : data.joints) {
    double force = 0.0;
    const auto position = _ecm.Component<gz::sim::components::JointPosition>(joint.entity);
    const auto velocity = _ecm.Component<gz::sim::components::JointVelocity>(joint.entity);
    if (position && velocity && !position->Data().empty() && !velocity->Data().empty()) {
      force = joint.kp * (joint.target - position->Data()[0]) - joint.kd * velocity->Data()[0];
      force = std::clamp(force, -joint.effort, joint.effort);
    }
    _ecm.SetComponentData<gz::sim::components::JointForceCmd>(joint.entity, {force});
  }
}

void LeggedDrive::PostUpdate(
  const gz::sim::UpdateInfo & _info,
  const gz::sim::EntityComponentManager & _ecm)
{
  auto & data = *this->dataPtr;
  if (_info.paused || !data.statePublisher) {
    return;
  }
  for (std::size_t i = 0; i < data.joints.size(); ++i) {
    const auto position = _ecm.Component<gz::sim::components::JointPosition>(data.joints[i].entity);
    const auto velocity = _ecm.Component<gz::sim::components::JointVelocity>(data.joints[i].entity);
    if (!position || !velocity || position->Data().empty() || velocity->Data().empty()) {
      return;
    }
    data.state.position[i] = position->Data()[0];
    data.state.velocity[i] = velocity->Data()[0];
  }
  const std::int64_t stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(_info.simTime).count();
  data.state.header.stamp.sec = static_cast<std::int32_t>(stamp / 1000000000);
  data.state.header.stamp.nanosec = static_cast<std::uint32_t>(stamp % 1000000000);
  data.statePublisher->publish(data.state);
}

}  // namespace arena_legged_gz

GZ_ADD_PLUGIN(
  arena_legged_gz::LeggedDrive,
  gz::sim::System,
  arena_legged_gz::LeggedDrive::ISystemConfigure,
  arena_legged_gz::LeggedDrive::ISystemPreUpdate,
  arena_legged_gz::LeggedDrive::ISystemPostUpdate)

GZ_ADD_PLUGIN_ALIAS(
  arena_legged_gz::LeggedDrive,
  "arena_legged_gz::LeggedDrive")
