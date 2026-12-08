#ifndef ARENA_LEGGED_GZ__LEGGED_DRIVE_HH_
#define ARENA_LEGGED_GZ__LEGGED_DRIVE_HH_

#include <memory>

#include <gz/sim/System.hh>

namespace arena_legged_gz
{

class LeggedDrivePrivate;

/// PD drive of a legged policy's joints: each joint holds its initial position until the
/// policy names it in a JointState on the command topic, then tracks that position target
/// with torque kp (target - q) - kd qdot, clamped to the joint's effort, every physics step.
/// After every physics step it publishes the joints' positions and velocities on the state
/// topic, stamped with the sim time of that step. A teleport of the model puts every joint
/// back at its initial position at rest, stops the base, and drops the targets the policy
/// sent before it.
class LeggedDrive
  : public gz::sim::System,
    public gz::sim::ISystemConfigure,
    public gz::sim::ISystemPreUpdate,
    public gz::sim::ISystemPostUpdate
{
public:
  LeggedDrive();
  ~LeggedDrive() override;

  void Configure(
    const gz::sim::Entity & _entity,
    const std::shared_ptr<const sdf::Element> & _sdf,
    gz::sim::EntityComponentManager & _ecm,
    gz::sim::EventManager & _eventMgr) override;

  void PreUpdate(
    const gz::sim::UpdateInfo & _info,
    gz::sim::EntityComponentManager & _ecm) override;

  void PostUpdate(
    const gz::sim::UpdateInfo & _info,
    const gz::sim::EntityComponentManager & _ecm) override;

private:
  std::unique_ptr<LeggedDrivePrivate> dataPtr;
};

}  // namespace arena_legged_gz

#endif  // ARENA_LEGGED_GZ__LEGGED_DRIVE_HH_
