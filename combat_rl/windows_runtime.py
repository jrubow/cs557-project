"""start on Windows with our helper watching the child processes"""
import os


def configure_supervised_windows_ipc():
    if os.name != 'nt' or os.environ.get('CS557_SUPERVISED_WINDOWS') != '1':
        return False
    from craftground.environment.socket_ipc import SocketIPC
    # the CraftGround code looks through every process for Unix /tmp/minecraftrl_ sockets
    # on Windows we use TCP, open_files() can get stuck poking at unrelated handles
    # let windows_run clean up this job and its child processes instead
    # queue workers checked for a free Minecraft runtime and TCP port before starting
    SocketIPC.remove_orphan_java_processes = lambda self: None
    return True
