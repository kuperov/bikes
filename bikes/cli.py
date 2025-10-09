#!/usr/bin/env python3
"""
Command-line interface for the bikes package.
"""

import argparse
import sys
from pathlib import Path

from .data import load_data, save_data


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Bikes - Impact analysis for a bike charity",
        prog="bikes"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Data loading command
    load_parser = subparsers.add_parser("load", help="Load data from pickle files")
    load_parser.add_argument(
        "--data-dir", 
        type=Path, 
        default=Path.cwd(),
        help="Directory containing data files (default: current directory)"
    )
    
    # Data saving command  
    save_parser = subparsers.add_parser("save", help="Save data to pickle files")
    save_parser.add_argument(
        "data_dict",
        help="Data dictionary to save (this would need to be implemented)"
    )
    
    # Version command
    version_parser = subparsers.add_parser("version", help="Show version information")
    
    args = parser.parse_args()
    
    if args.command == "load":
        try:
            data = load_data()
            print(f"✓ Loaded {len(data['data'])} survey records")
            print(f"✓ Loaded {len(data['cases'])} cases")
            print(f"✓ Loaded {len(data['repair_codes'])} repair codes")
        except Exception as e:
            print(f"✗ Error loading data: {e}")
            sys.exit(1)
            
    elif args.command == "save":
        print("✗ Save command not yet implemented")
        sys.exit(1)
        
    elif args.command == "version":
        from . import __version__
        print(f"bikes version {__version__}")
        
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
