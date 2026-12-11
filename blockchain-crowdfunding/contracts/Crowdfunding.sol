// SPDX-License-Identifier: MIT
pragma solidity 0.8.30;

/// @notice All-or-nothing funding; a local demonstration, not production escrow.
contract Crowdfunding {
    struct Campaign {
        address creator;
        uint256 goal;
        uint256 deadline;
        uint256 raised;
        bool claimed;
    }

    Campaign[] public campaigns;
    mapping(uint256 => mapping(address => uint256)) public pledged;

    error InvalidTerms();
    error CampaignClosed();
    error NotSuccessful();
    error NotRefundable();
    error NotCreator();
    error PaymentFailed();

    event Created(uint256 indexed id, address indexed creator, uint256 goal, uint256 deadline);
    event Pledged(uint256 indexed id, address indexed contributor, uint256 amount);
    event Claimed(uint256 indexed id, uint256 amount);
    event Refunded(uint256 indexed id, address indexed contributor, uint256 amount);

    function count() external view returns (uint256) {
        return campaigns.length;
    }

    function create(uint256 goal, uint256 duration) external returns (uint256 id) {
        if (goal == 0 || duration < 60 || duration > 30 days) revert InvalidTerms();
        id = campaigns.length;
        uint256 deadline = block.timestamp + duration;
        campaigns.push(Campaign(msg.sender, goal, deadline, 0, false));
        emit Created(id, msg.sender, goal, deadline);
    }

    function fund(uint256 id) external payable {
        Campaign storage c = campaigns[id];
        if (block.timestamp >= c.deadline) revert CampaignClosed();
        if (msg.value == 0) revert InvalidTerms();
        pledged[id][msg.sender] += msg.value;
        c.raised += msg.value;
        emit Pledged(id, msg.sender, msg.value);
    }

    function claim(uint256 id) external {
        Campaign storage c = campaigns[id];
        if (msg.sender != c.creator) revert NotCreator();
        if (block.timestamp < c.deadline || c.raised < c.goal || c.claimed) revert NotSuccessful();
        c.claimed = true;
        emit Claimed(id, c.raised);
        _pay(c.creator, c.raised);
    }

    function refund(uint256 id) external {
        Campaign storage c = campaigns[id];
        uint256 amount = pledged[id][msg.sender];
        if (block.timestamp < c.deadline || c.raised >= c.goal || amount == 0) revert NotRefundable();
        pledged[id][msg.sender] = 0;
        emit Refunded(id, msg.sender, amount);
        _pay(msg.sender, amount);
    }

    function _pay(address recipient, uint256 amount) private {
        (bool success, ) = payable(recipient).call{value: amount}("");
        if (!success) revert PaymentFailed();
    }
}
